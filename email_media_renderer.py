"""
Email Media Renderer
====================
Renders HTML email files to AVIF images using Playwright.
- Static emails: single screenshot → AVIF
- Animated emails: renders with GIF-aware wait, captures full page → AVIF
- Resume-capable checkpoint system
- Parallel async workers with shared image URL cache
- Output: AVIF files + updated JSON files in output folder

Usage:
    python email_media_renderer.py

Requirements:
    pip install playwright beautifulsoup4 aiohttp pillow tqdm
    playwright install chromium
"""

import os
import sys
import json
import time
import asyncio
import base64
import io
import logging
import subprocess
import shutil
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import aiohttp
from bs4 import BeautifulSoup
from PIL import Image
from tqdm import tqdm

try:
    from playwright.async_api import async_playwright
except ImportError:
    print("ERROR: Playwright not installed. Run: pip install playwright && playwright install chromium")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

SOURCE_DIR   = Path(r"C:\Users\reing\Desktop\Finest\emails_jsons\emails_jsons")
OUTPUT_DIR   = Path(r"C:\Users\reing\Desktop\Finest\output _mail media")
CHECKPOINT   = SOURCE_DIR / ".processor_checkpoint.json"

# Render settings
EMAIL_WIDTH    = 600
DEVICE_SCALE   = 2          # 2× for retina-quality output
MAX_HEIGHT     = 15000      # cap to avoid runaway pages
AVIF_QUALITY   = 82         # 0-100; 80-85 is excellent quality/size balance

# Parallelism
PARALLEL       = 3          # concurrent browser pages
THREAD_WORKERS = 5        # thread pool for AVIF conversion & file I/O

# Wait times (ms)
STATIC_WAIT_MS   = 2000     # handle dynamic content
ANIMATED_WAIT_MS = 2000     # initial wait for GIF/CSS animations

# Animated/Video settings
ANIM_DURATION_S = 4         # record 4 seconds to allow trimming
ANIM_FPS        = 12        # target FPS for aAVIF

# HTTP settings
HTTP_LIMIT          = 64
HTTP_LIMIT_PER_HOST = 16
HTTP_TIMEOUT_S      = 10

# Sync cadence
CKPT_EVERY = 20             # save checkpoint every N completed items

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────

def load_checkpoint(path: Path) -> set:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            done = set(data.get("done", []))
            log.info(f"✅ Checkpoint loaded — {len(done):,} already processed")
            return done
    except Exception as e:
        log.warning(f"Could not read checkpoint: {e}")
    return set()


def save_checkpoint(path: Path, done: set) -> None:
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"done": sorted(done), "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "count": len(done)}, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)
    except Exception as e:
        log.warning(f"Checkpoint save failed: {e}")


# ─────────────────────────────────────────────────────────────
# JSON HELPERS
# ─────────────────────────────────────────────────────────────

def load_json_file(path: Path) -> dict:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            continue
    raise ValueError(f"Cannot parse JSON: {path}")


def save_json_file(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ─────────────────────────────────────────────────────────────
# IMAGE INLINING
# ─────────────────────────────────────────────────────────────

_img_cache: dict[str, str] = {}
_img_cache_lock = asyncio.Lock()

FETCH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
}

_EXT_CT = {
    "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
    "gif": "image/gif", "webp": "image/webp", "svg": "image/svg+xml",
}


async def _fetch_and_cache(src: str, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore) -> Optional[str]:
    if not src or not src.startswith("http"):
        return None
    if src in _img_cache:
        return _img_cache[src]

    async with semaphore:
        if src in _img_cache:
            return _img_cache[src]
        try:
            async with session.get(src, timeout=aiohttp.ClientTimeout(total=HTTP_TIMEOUT_S)) as r:
                if r.status == 200:
                    content = await r.read()
                    ct = r.headers.get("content-type", "").split(";")[0].strip()
                    if not ct or ct == "application/octet-stream":
                        ext = src.split("?")[0].rsplit(".", 1)[-1].lower()
                        ct = _EXT_CT.get(ext, "image/png")
                    data_uri = f"data:{ct};base64,{base64.b64encode(content).decode()}"
                    async with _img_cache_lock:
                        _img_cache[src] = data_uri
                    return data_uri
        except Exception:
            pass
    return None


async def inline_images(html_str: str, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore) -> str:
    soup = BeautifulSoup(html_str, "html.parser")
    
    # 1. Standard <img> tags
    imgs = [img for img in soup.find_all("img") if img.get("src", "").startswith("http")]
    
    # 2. Elements with background-image style
    bg_elements = []
    bg_url_pattern = re.compile(r'background-image:\s*url\([\'"]?(http[^\'"\)]+)[\'"]?\)', re.IGNORECASE)
    
    for el in soup.find_all(style=True):
        style = el.get("style", "")
        match = bg_url_pattern.search(style)
        if match:
            bg_elements.append((el, match.group(1), style))

    if not imgs and not bg_elements:
        return html_str

    # Gather all unique URLs
    all_urls = list(set([img["src"] for img in imgs] + [url for el, url, style in bg_elements]))
    tasks = [_fetch_and_cache(url, session, semaphore) for url in all_urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    url_map = {}
    for url, data_uri in zip(all_urls, results):
        if isinstance(data_uri, str) and data_uri:
            url_map[url] = data_uri

    # Replace <img> src
    for img in imgs:
        if img["src"] in url_map:
            img["src"] = url_map[img["src"]]
            
    # Replace background-image style
    for el, url, style in bg_elements:
        if url in url_map:
            new_style = bg_url_pattern.sub(f'background-image: url("{url_map[url]}")', style)
            el["style"] = new_style
            
    return str(soup)


def detect_email_width(html_str: str) -> int:
    """
    Tries to find the intended width of the email by looking for 
    width attributes on the outermost table or container.
    """
    try:
        soup = BeautifulSoup(html_str, "html.parser")
        # Look for table with width attribute
        main_table = soup.find("table", width=True)
        if main_table and main_table.get("width"):
            w = main_table.get("width")
            if str(w).isdigit():
                return int(w)
        
        # Look for the first element with a fixed pixel width in style
        for el in soup.find_all(style=True):
            style = el.get("style", "").lower()
            if "width:" in style:
                match = re.search(r"width:\s*(\d+)px", style)
                if match:
                    return int(match.group(1))
    except Exception:
        pass
    return EMAIL_WIDTH # fallback to 600


# ─────────────────────────────────────────────────────────────
# AVIF CONVERSION
# ─────────────────────────────────────────────────────────────

def png_bytes_to_avif(png_bytes: bytes, out_path: Path, quality: int) -> None:
    img = Image.open(io.BytesIO(png_bytes))
    if img.mode in ("RGBA", "LA", "PA"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        mask = img.split()[-1] if img.mode in ("RGBA", "LA") else None
        bg.paste(img.convert("RGB"), mask=mask)
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    
    avif_str = str(out_path)
    try:
        img.save(avif_str, format="AVIF", quality=quality, speed=6)
    except Exception:
        img.save(avif_str, format="WEBP", quality=quality, method=4)


# ─────────────────────────────────────────────────────────────
# RENDER LOGIC
# ─────────────────────────────────────────────────────────────

async def setup_page(ctx):
    page = await ctx.new_page()
    async def block_slow(route):
        if route.request.resource_type in ("font", "websocket", "eventsource", "media"):
            if not route.request.url.startswith("data:"):
                await route.abort()
                return
        await route.continue_()
    await page.route("**/*", block_slow)
    return page


async def wait_for_page_stabilization(page, timeout_ms=10000):
    """
    Advanced stabilization:
    1. Wait for images to have naturalWidth > 0.
    2. Wait for document height to stop changing.
    3. Check for common loading/skeleton classes.
    """
    await page.evaluate("""async (timeout) => {
        const sleep = ms => new Promise(res => setTimeout(res, ms));
        const startTime = Date.now();
        
        let lastHeight = document.body.scrollHeight;
        let stableCycles = 0;
        
        while (Date.now() - startTime < timeout) {
            // 1. Check images
            const imgs = Array.from(document.querySelectorAll('img[src]'));
            const loadedCount = imgs.filter(img => img.complete && img.naturalWidth > 0).length;
            const isImagesLoaded = imgs.length === 0 || (loadedCount / imgs.length) >= 0.9;
            
            // 2. Check height stability
            const currentHeight = document.body.scrollHeight;
            if (currentHeight === lastHeight) {
                stableCycles++;
            } else {
                stableCycles = 0;
                lastHeight = currentHeight;
            }
            
            // 3. Check for loading patterns (skeletons, spinners)
            const loadingSelectors = ['.skeleton', '.loading', '.shimmer', '[class*="loading-"]', '[class*="skeleton-"]'];
            const hasLoadingElements = loadingSelectors.some(sel => document.querySelector(sel) !== null);
            
            if (isImagesLoaded && stableCycles >= 5 && !hasLoadingElements) {
                return true; // Stabilized
            }
            
            await sleep(200);
        }
        return false; // Timeout
    }""", timeout_ms)


async def process_one(
    stem: str,
    browser,
    session: aiohttp.ClientSession,
    img_semaphore: asyncio.Semaphore,
    loop: asyncio.AbstractEventLoop,
    thread_pool: ThreadPoolExecutor,
) -> str:
    json_path = SOURCE_DIR / f"{stem}.json"
    data = await loop.run_in_executor(thread_pool, load_json_file, json_path)
    
    html_file = data.get("email_html_file", "")
    design_type = data.get("email_design_type", "static").lower()
    is_animated = (design_type == "animated")
    html_path = SOURCE_DIR / html_file
    
    if not html_path.exists():
        raise FileNotFoundError(f"HTML not found: {html_path}")

    raw_html = await loop.run_in_executor(thread_pool, lambda: html_path.read_text(encoding="utf-8", errors="replace"))
    inlined_html = await inline_images(raw_html, session, img_semaphore)

    # --- DYNAMIC WIDTH & STATIC OVERRIDE ---
    detected_width = await loop.run_in_executor(thread_pool, detect_email_width, inlined_html)
    
    # Force static for Zeelool/Xun Meng (they have 1x1 GIF trackers but are effectively static)
    brand_name = data.get("brand_name", "").lower()
    if "zeelool" in brand_name or "xun-meng" in stem.lower():
        is_animated = False
        log.info(f"⚡ Forced STATIC for {stem}")

    render_width = detected_width if (detected_width and detected_width > 300) else EMAIL_WIDTH
    if render_width != EMAIL_WIDTH:
        log.info(f"📏 Adaptive width: {render_width}px for {stem}")

    avif_path = OUTPUT_DIR / f"{stem}.avif"

    if not is_animated:
        # --- STATIC PATH ---
        ctx = await browser.new_context(
            viewport={"width": render_width, "height": 800},
            device_scale_factor=DEVICE_SCALE,
        )
        page = await setup_page(ctx)
        try:
            await page.set_content(inlined_html, wait_until="networkidle")
            
            # --- Trigger Lazy Loading (Robust Scroll) ---
            await page.evaluate("""async () => {
                const sleep = ms => new Promise(res => setTimeout(res, ms));
                let totalHeight = 0;
                let distance = 400; // Step size
                while (totalHeight < document.body.scrollHeight) {
                    window.scrollBy(0, distance);
                    totalHeight += distance;
                    await sleep(150); // Pause for JS to trigger
                }
                window.scrollTo(0, 0);
            }""")

            # Wait for images and height to stabilize
            await wait_for_page_stabilization(page)
            
            height = min(int(await page.evaluate("document.body.scrollHeight")), MAX_HEIGHT)
            await page.set_viewport_size({"width": render_width, "height": height})
            await page.wait_for_timeout(500) # Small buffer for final layout
            
            png_bytes = await page.screenshot(full_page=True, scale="device")
            await loop.run_in_executor(thread_pool, png_bytes_to_avif, png_bytes, avif_path, AVIF_QUALITY)
        finally:
            await ctx.close()
    else:
        # --- ANIMATED PATH ---
        # Get stable height first
        ctx_h = await browser.new_context(viewport={"width": render_width, "height": 2000})
        page_h = await ctx_h.new_page()
        try:
            await page_h.set_content(inlined_html, wait_until="networkidle")
            await wait_for_page_stabilization(page_h, timeout_ms=5000)
            height = min(int(await page_h.evaluate("document.body.scrollHeight") or 800), MAX_HEIGHT)
        finally:
            await ctx_h.close()

        # Record video
        vdir = Path(f".v_{stem}")
        vdir.mkdir(exist_ok=True)
        ctx = await browser.new_context(
            viewport={"width": render_width, "height": height},
            record_video_dir=str(vdir),
            record_video_size={"width": render_width, "height": height}
        )
        page = await setup_page(ctx)
        try:
            await page.set_content(inlined_html, wait_until="networkidle")
            await wait_for_page_stabilization(page)
            await page.wait_for_timeout(ANIM_DURATION_S * 1000)
            v_path = await page.video.path()
            await ctx.close()

            def convert():
                try:
                    probe = subprocess.run([
                        "ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", str(v_path)
                    ], capture_output=True, text=True)
                    duration = float(probe.stdout.strip() or 0)
                    start_time = max(0, duration - ANIM_DURATION_S + 0.2)
                    
                    cmd = [
                        "ffmpeg", "-y", "-ss", f"{start_time:.2f}", "-i", str(v_path),
                        "-c:v", "libaom-av1", "-crf", "35", "-cpu-used", "6",
                        "-still-picture", "0", "-pix_fmt", "yuv420p",
                        "-vf", f"fps={ANIM_FPS}", "-f", "avif", str(avif_path)
                    ]
                    subprocess.run(cmd, capture_output=True, check=True)
                finally:
                    if vdir.exists(): shutil.rmtree(vdir, ignore_errors=True)
            
            await loop.run_in_executor(thread_pool, convert)
        finally:
            if vdir.exists(): shutil.rmtree(vdir, ignore_errors=True)

    # Update metadata
    data.pop("email_html_file", None)
    data.pop("media_file", None)
    data["email_media"] = f"{stem}.avif"
    await loop.run_in_executor(thread_pool, save_json_file, OUTPUT_DIR / f"{stem}.json", data)
    return "animated" if is_animated else "static"


async def run(todo: list[str], done_set: set) -> dict:
    loop = asyncio.get_event_loop()
    img_semaphore = asyncio.Semaphore(64)
    thread_pool = ThreadPoolExecutor(max_workers=THREAD_WORKERS)
    stats = {"ok": 0, "err": 0, "static": 0, "animated": 0}
    errors = []
    lock = asyncio.Lock()
    last_ckpt = 0

    queue = asyncio.Queue()
    for s in todo: await queue.put(s)

    pbar = tqdm(total=len(todo), unit="email", ncols=100)

    pw = await async_playwright().start()
    browser = await pw.chromium.launch(headless=True, args=["--no-sandbox", "--disable-gpu", "--hide-scrollbars"])
    
    http_session = aiohttp.ClientSession(headers=FETCH_HEADERS)

    async def worker(wid):
        nonlocal last_ckpt
        while not queue.empty():
            try:
                stem = queue.get_nowait()
            except: break
            try:
                dt = await process_one(stem, browser, http_session, img_semaphore, loop, thread_pool)
                async with lock:
                    done_set.add(stem)
                    stats["ok"] += 1
                    stats[dt] += 1
            except Exception as e:
                async with lock:
                    stats["err"] += 1
                    errors.append({"stem": stem, "error": str(e)})
            finally:
                queue.task_done()
                pbar.update(1)
                async with lock:
                    if (stats["ok"] + stats["err"]) - last_ckpt >= CKPT_EVERY:
                        last_ckpt = stats["ok"] + stats["err"]
                        save_checkpoint(CHECKPOINT, done_set)
        
    await asyncio.gather(*[worker(i) for i in range(PARALLEL)])
    pbar.close()
    await http_session.close()
    await browser.close()
    await pw.stop()
    save_checkpoint(CHECKPOINT, done_set)
    return {"stats": stats, "errors": errors}


def main():
    log.info(f"Source: {SOURCE_DIR} | Output: {OUTPUT_DIR}")
    if not SOURCE_DIR.exists(): sys.exit(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_stems = sorted([p.stem for p in SOURCE_DIR.glob("*.json") if not p.name.startswith(".")])
    done_set = load_checkpoint(CHECKPOINT)
    
    # We want to re-render everything to apply the new fixes
    todo = [s for s in all_stems]
    
    if not todo:
        log.info("Everything already processed!")
        return

    res = asyncio.run(run(todo, done_set))
    log.info(f"Done! OK: {res['stats']['ok']} | Errors: {res['stats']['err']}")

if __name__ == "__main__":
    main()
