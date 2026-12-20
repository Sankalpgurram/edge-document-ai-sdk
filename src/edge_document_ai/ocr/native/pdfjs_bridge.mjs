
import fs from "node:fs";
import { performance } from "node:perf_hooks";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const sdkRoot = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)),
    "../../../.."
);

const runtimePath = process.env.EDGE_DOCUMENT_AI_PDFJS_RUNTIME
    ? path.resolve(process.env.EDGE_DOCUMENT_AI_PDFJS_RUNTIME)
    : path.join(sdkRoot, "runtime", "pdfjs");

const require = createRequire(
    path.join(runtimePath, "package.json")
);

const pdfjsLib = await import(
    require.resolve("pdfjs-dist/legacy/build/pdf.mjs")
);

async function extractPDF(pdfPath) {
    const startTime = performance.now();

    if (!fs.existsSync(pdfPath)) {
        throw new Error("PDF file does not exist");
    }

    const data = new Uint8Array(fs.readFileSync(pdfPath));

    const loadingTask = pdfjsLib.getDocument({
        data,
        useSystemFonts: true,
        isEvalSupported: false
    });

    const pdf = await loadingTask.promise;
    const regions = [];
    const pageTexts = [];

    for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber++) {
        const page = await pdf.getPage(pageNumber);
        const content = await page.getTextContent();
        const pageItems = [];

        for (const item of content.items) {
            if (typeof item.str !== "string" || !item.str.trim()) {
                continue;
            }

            const text = item.str.trim();

            regions.push({
                text,
                confidence: null,
                bounding_box: null,
                page_number: pageNumber
            });

            pageItems.push(text);
        }

        pageTexts.push(pageItems.join(" "));
    }

    const processingTime = performance.now() - startTime;

    return {
        engine: "pdfjs",
        full_text: pageTexts.join("\n"),
        regions,
        language: "unknown",
        processing_time_ms: processingTime
    };
}

try {
    if (process.argv.length !== 3) {
        throw new Error("Usage: node pdfjs_bridge.mjs <pdf_path>");
    }

    const result = await extractPDF(process.argv[2]);
    process.stdout.write(JSON.stringify(result));
} catch (error) {
    process.stderr.write(`PDF.js Error: ${error.message}\n`);
    process.exitCode = 1;
}
