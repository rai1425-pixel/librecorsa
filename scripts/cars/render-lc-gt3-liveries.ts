/**
 * Renders every LC-GT3 procedural livery (`src/lib/render/lc-gt3-livery-painter.ts`) into
 * `docs/cars/lc-gt3/liveries/`:
 * - `<id>.webp`: 2048px Canvas 2D atlas scaled to 1024px (with the LC-GT3 line overlay by default)
 * - `<id>-car.webp`: front 3/4 view of the 3D LC-GT3 wearing the livery via `scripts/cars/car-thumbs/render.ts`
 *   when `public/cars/lc-gt3/model/lc-gt3.glb` is present.
 *
 * Usage:
 *   npx tsx scripts/cars/render-lc-gt3-liveries.ts [--no-overlay] [--no-car] [--size 1024]
 */
import { createServer } from "node:http";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";
import { build } from "esbuild";
import { chromium, type Browser } from "playwright-core";
import sharp from "sharp";
import type { ThumbRenderApi } from "./car-thumbs/render";

const ROOT = process.cwd();
const PUBLIC = join(ROOT, "public");
const OUT_DIR = join(ROOT, "docs", "cars", "lc-gt3", "liveries");
const OVERLAY_PATH = join(ROOT, "docs", "livery-templates", "lc-gt3", "lc-gt3-overlay.png");
const GLB_PATH = join(PUBLIC, "cars", "lc-gt3", "model", "lc-gt3.glb");

const MIME: Record<string, string> = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".glb": "model/gltf-binary",
  ".json": "application/json",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".webp": "image/webp",
  ".ktx2": "image/ktx2",
  ".wasm": "application/wasm",
  ".bin": "application/octet-stream",
};

async function renderCarShots(browser: Browser, ids: readonly string[]): Promise<void> {
  const work = mkdtempSync(join(tmpdir(), "lc-gt3-livery-car-"));
  const server = createServer((req, res) => {
    const url = new URL(req.url ?? "/", "http://x");
    const file = url.pathname.startsWith("/__thumbs/")
      ? join(work, url.pathname.slice("/__thumbs/".length) || "index.html")
      : normalize(join(PUBLIC, decodeURIComponent(url.pathname)));
    if (!file.startsWith(work) && !file.startsWith(PUBLIC)) return void res.writeHead(403).end();
    if (!existsSync(file) || !statSync(file).isFile()) return void res.writeHead(404).end();
    res.writeHead(200, { "content-type": MIME[extname(file)] ?? "application/octet-stream" }).end(readFileSync(file));
  });

  try {
    await build({
      entryPoints: [join(ROOT, "scripts/cars/car-thumbs/render.ts")],
      bundle: true,
      format: "esm",
      outfile: join(work, "render.js"),
      tsconfig: join(ROOT, "tsconfig.json"),
      define: {
        "process.env.NEXT_PUBLIC_BASE_PATH": '""',
        "process.env.NEXT_PUBLIC_HOSTED_CONTENT": '"1"',
        "process.env.NODE_ENV": '"production"',
        "process.env": "{}",
      },
      logLevel: "warning",
    });
    writeFileSync(
      join(work, "index.html"),
      '<!doctype html><meta charset="utf-8"><body style="margin:0;background:transparent"><script type="module" src="/__thumbs/render.js"></script>'
    );

    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    const port = (server.address() as { port: number }).port;

    const page = await browser.newPage({ viewport: { width: 960, height: 540 } });
    page.on("pageerror", (e) => console.error(`  pageerror: ${e.message}`));
    try {
      await page.goto(`http://127.0.0.1:${port}/__thumbs/?car=lc-gt3`);
      const ready = await page
        .waitForFunction(
          () => {
            const w = window as unknown as { __thumbReady?: boolean; __thumbError?: string };
            return w.__thumbReady ? "ready" : w.__thumbError ? `error:${w.__thumbError}` : null;
          },
          undefined,
          { timeout: 120_000 }
        )
        .then((h) => h.jsonValue() as Promise<string>);
      if (ready.startsWith("error:")) throw new Error(ready.slice(6));

      for (const id of ids) {
        const dataUrl = await page.evaluate(
          (skinId) => (window as unknown as { __thumbApi: ThumbRenderApi }).__thumbApi.snapSkin(skinId),
          id
        );
        const png = Buffer.from(dataUrl.slice(dataUrl.indexOf(",") + 1), "base64");
        const webp = await sharp(png)
          .trim({ threshold: 1 })
          .resize(720, 405, { fit: "contain", background: { r: 28, g: 31, b: 36, alpha: 1 } })
          .flatten({ background: { r: 28, g: 31, b: 36 } })
          .webp({ quality: 84 })
          .toBuffer();
        const outPath = join(OUT_DIR, `${id}-car.webp`);
        writeFileSync(outPath, webp);
        console.log(`  car ${id} -> ${outPath} (${(webp.length / 1024).toFixed(1)} KB)`);
      }
      await page.evaluate(() => (window as unknown as { __thumbApi?: ThumbRenderApi }).__thumbApi?.dispose()).catch(() => {});
    } finally {
      await page.close().catch(() => {});
    }
  } finally {
    server.close();
    rmSync(work, { recursive: true, force: true });
  }
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const withOverlay = !args.includes("--no-overlay");
  const withCar = !args.includes("--no-car") && existsSync(GLB_PATH);
  const sizeIdx = args.indexOf("--size");
  const outSize = sizeIdx >= 0 && args[sizeIdx + 1] ? Number(args[sizeIdx + 1]) : 1024;

  const entry = `
    import { LC_GT3_ATLAS_SIZE, LC_GT3_LIVERIES, renderLcGt3LiveryToContext } from "./src/lib/render/lc-gt3-livery-painter";
    window.__renderAll = () => {
      const canvas = document.createElement("canvas");
      canvas.width = LC_GT3_ATLAS_SIZE;
      canvas.height = LC_GT3_ATLAS_SIZE;
      const ctx = canvas.getContext("2d");
      return LC_GT3_LIVERIES.map((spec) => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        renderLcGt3LiveryToContext(ctx, spec, LC_GT3_ATLAS_SIZE);
        return { id: spec.id, name: spec.name, png: canvas.toDataURL("image/png") };
      });
    };
  `;

  const bundled = await build({
    stdin: { contents: entry, resolveDir: ROOT, loader: "ts" },
    bundle: true,
    write: false,
    format: "iife",
    tsconfig: join(ROOT, "tsconfig.json"),
    logLevel: "warning",
  });
  const code = bundled.outputFiles[0].text;

  const gpuArgs = process.platform === "darwin" ? ["--use-angle=metal"] : [];
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CAR_THUMBS_CHROME ? { executablePath: process.env.CAR_THUMBS_CHROME } : { channel: "chrome" }),
    args: [...gpuArgs, "--enable-gpu", "--ignore-gpu-blocklist"],
  });

  try {
    const page = await browser.newPage();
    await page.setContent("<!doctype html><meta charset='utf-8'><body></body>");
    await page.addScriptTag({ content: code });
    const items = await page.evaluate(() =>
      (window as unknown as { __renderAll: () => { id: string; name: string; png: string }[] }).__renderAll()
    );
    await page.close();

    mkdirSync(OUT_DIR, { recursive: true });
    const overlayBuf =
      withOverlay && existsSync(OVERLAY_PATH)
        ? await sharp(readFileSync(OVERLAY_PATH)).resize(outSize, outSize, { kernel: "lanczos3" }).png().toBuffer()
        : null;

    for (const item of items) {
      const pngBuf = Buffer.from(item.png.slice(item.png.indexOf(",") + 1), "base64");
      let img = sharp(pngBuf).resize(outSize, outSize, { kernel: "lanczos3" });
      if (overlayBuf) img = img.composite([{ input: overlayBuf, blend: "over" }]);
      const webp = await img.webp({ quality: 82 }).toBuffer();
      const outPath = join(OUT_DIR, `${item.id}.webp`);
      writeFileSync(outPath, webp);
      console.log(`  ok  ${item.id} (${item.name}) -> ${outPath} (${(webp.length / 1024).toFixed(1)} KB)`);
    }

    if (withCar) {
      await renderCarShots(
        browser,
        items.map((i) => i.id)
      );
    }
  } finally {
    await browser.close().catch(() => {});
  }
}

void main().catch((err) => {
  console.error(err instanceof Error ? err.stack ?? err.message : err);
  process.exit(1);
});
