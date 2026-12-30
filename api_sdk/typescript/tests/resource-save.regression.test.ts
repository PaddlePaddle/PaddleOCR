import { createServer, type Server } from "node:http";
import { mkdtemp, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, test } from "vitest";
import {
  InvalidRequestError,
  PaddleOCRClient,
  type DocParsingResult,
} from "../src/index.js";

async function withResourceServer(
  routes: Record<string, string>,
  fn: (baseUrl: string, paths: string[]) => Promise<void>,
): Promise<void> {
  const paths: string[] = [];
  const server: Server = createServer((req, res) => {
    const path = (req.url ?? "/").split("?")[0];
    paths.push(path);
    const body = routes[path];
    if (body === undefined) {
      res.writeHead(404);
      res.end("missing");
      return;
    }
    res.writeHead(200, {
      "Content-Type": "application/octet-stream",
      "Content-Length": String(Buffer.byteLength(body)),
    });
    res.end(body);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const port = typeof address === "object" && address ? address.port : 0;
  try {
    await fn(`http://127.0.0.1:${port}`, paths);
  } finally {
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

async function withTempDir(fn: (dir: string) => Promise<void>): Promise<void> {
  const dir = await mkdtemp(join(tmpdir(), "paddleocr-resource-regression-"));
  try {
    await fn(dir);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

function makeClient(baseUrl: string): PaddleOCRClient {
  return new PaddleOCRClient({
    token: "token",
    baseUrl,
    requestTimeout: 2000,
    pollTimeout: 2000,
  });
}

async function exists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

describe("resource save safety regressions", () => {
  test("saveResource honors filename option", async () => {
    await withResourceServer(
      { "/resource/original.png": "custom-content" },
      async (baseUrl) => {
        await withTempDir(async (dir) => {
          const client = makeClient(baseUrl);
          const saved = await client.saveResource(
            `${baseUrl}/resource/original.png`,
            dir,
            { filename: "custom.png" },
          );
          expect(saved).toBe(join(dir, "custom.png"));
          await expect(readFile(join(dir, "custom.png"), "utf8")).resolves.toBe(
            "custom-content",
          );
          expect(await exists(join(dir, "original.png"))).toBe(false);
        });
      },
    );
  });

  test("saveResource accepts query-string URLs and non-ASCII filenames", async () => {
    await withResourceServer(
      { "/resource/original.png": "content" },
      async (baseUrl, paths) => {
        await withTempDir(async (dir) => {
          const client = makeClient(baseUrl);
          const saved = await client.saveResource(
            `${baseUrl}/resource/original.png?token=abc`,
            dir,
            { filename: "图片.png" },
          );
          expect(saved).toBe(join(dir, "图片.png"));
          await expect(readFile(join(dir, "图片.png"), "utf8")).resolves.toBe(
            "content",
          );
          expect(paths).toEqual(["/resource/original.png"]);
        });
      },
    );
  });

  test("saveResource rejects unsafe filename option", async () => {
    await withResourceServer(
      { "/resource/original.png": "content" },
      async (baseUrl) => {
        await withTempDir(async (dir) => {
          const client = makeClient(baseUrl);
          await expect(
            client.saveResource(`${baseUrl}/resource/original.png`, dir, {
              filename: "../escape.png",
            }),
          ).rejects.toBeInstanceOf(InvalidRequestError);
          expect(await exists(join(dir, "..", "escape.png"))).toBe(false);
        });
      },
    );
  });

  test.each([
    "data:text/plain,hello",
    "file:///etc/passwd",
    "ftp://example.test/resource.png",
  ])("saveResource rejects non-http scheme URL: %s", async (resourceUrl) => {
    await withTempDir(async (dir) => {
      const client = makeClient("http://127.0.0.1:1");
      await expect(
        client.saveResource(resourceUrl, dir),
      ).rejects.toBeInstanceOf(InvalidRequestError);
    });
  });

  test("concurrent saves without overwrite map EEXIST to InvalidRequestError", async () => {
    await withResourceServer(
      { "/resource/race.png": "race-bytes" },
      async (baseUrl) => {
        await withTempDir(async (dir) => {
          const client = makeClient(baseUrl);
          const url = `${baseUrl}/resource/race.png`;
          const results = await Promise.allSettled([
            client.saveResource(url, dir),
            client.saveResource(url, dir),
          ]);
          const fulfilled = results.filter((r) => r.status === "fulfilled");
          const rejected = results.filter(
            (r): r is PromiseRejectedResult => r.status === "rejected",
          );
          expect(fulfilled).toHaveLength(1);
          expect(rejected).toHaveLength(1);
          expect(rejected[0].reason).toBeInstanceOf(InvalidRequestError);
          await expect(readFile(join(dir, "race.png"), "utf8")).resolves.toBe(
            "race-bytes",
          );
        });
      },
    );
  });

  test("saveDocumentParsingResultResources skips empty resource URLs", async () => {
    await withResourceServer(
      { "/resource/b": "B" },
      async (baseUrl, paths) => {
        await withTempDir(async (dir) => {
          const client = makeClient(baseUrl);
          const result: DocParsingResult = {
            jobId: "job-1",
            pages: [
              {
                markdownText: "",
                markdownImages: { "a.png": "", "b.png": `${baseUrl}/resource/b` },
                outputImages: {},
              },
            ],
          };
          const saved = await client.saveDocumentParsingResultResources(result, dir);
          expect(saved).toEqual([join(dir, "b.png")]);
          expect(await exists(join(dir, "a.png"))).toBe(false);
          expect(paths).toEqual(["/resource/b"]);
        });
      },
    );
  });
});
