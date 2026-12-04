import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const frames = {}; // id: ImageBitmap array
const timers = {}; // id: setInterval handle
const td = new TextDecoder();

function getNode(id) {
    // id can be "12" or "5:12" (subgraph): we'll use last segment
    const last = String(id).split(":").pop();
    return app.canvas?.graph?.getNodeById?.(Number(last))
        ?? app.graph.getNodeById(Number(last));
}

function stopPreview(id) {
    if (timers[id]) clearInterval(timers[id]);
    delete timers[id];
    frames[id]?.forEach((b) => b?.close?.());
    delete frames[id];
}

function stopAll() {
    for (const id of Object.keys(timers)) stopPreview(id);
}

function fitHeight(node) {
    node.setSize([node.size[0], node.computeSize([node.size[0], node.size[1]])[1]]);
    node.graph?.setDirtyCanvas(true, true);
}

function getPreviewCtx(id, width, height) {
    const node = getNode(id);
    if (!node) return undefined;
    node.widgets ??= []; // avoids .find to give error

    let w = node.widgets.find((x) => x.name == "gtnodes_latentpreview");
    if (!w) {
        // Remove native preview, if present
        const native = node.widgets.findIndex((x) => x.name == "$$canvas-image-preview");
        if (native >= 0) { node.imgs = []; node.widgets.splice(native, 1); }

        const canvasEl = document.createElement("canvas");
        canvasEl.style.width = "100%";
        w = node.addDOMWidget("gtnodes_latentpreview", "gtcanvas", canvasEl, {
            serialize: false,
            hideOnZoom: false,
        });
        w.serialize = false;

        // Sends events to LiteGraph canvas, like VHS
        for (const [ev, fn] of [
            ["contextmenu", "_mousedown_callback"],
            ["pointerdown", "_mousedown_callback"],
            ["mousewheel", "_mousewheel_callback"],
            ["pointermove", "_mousemove_callback"],
            ["pointerup", "_mouseup_callback"],
        ]) {
            canvasEl.addEventListener(ev, (e) => {
                e.preventDefault();
                return app.canvas[fn](e);
            }, true);
        }

        w.computeSize = function (width) {
            if (this.aspectRatio) {
                let h = (node.size[0] - 20) / this.aspectRatio + 10;
                if (!(h > 0)) h = 0;
                this.computedHeight = h + 10;
                return [width, h];
            }
            return [width, -4];
        };
    }

    const el = w.element;
    if (el.width != width || el.height != height) {
        w.aspectRatio = width / height;
        el.width = width;
        el.height = height;
        fitHeight(node);
    }
    return el.getContext("2d");
}

function startPreview(id, length, rate) {
    const node = getNode(id);
    if (!node) return;
    if (timers[id]) clearInterval(timers[id]);

    frames[id] = new Array(length);
    let idx = 0;

    timers[id] = setInterval(() => {
        const arr = frames[id];
        if (!arr) return;
        for (let k = 0; k < arr.length; k++) {
            const j = (idx + k) % arr.length;
            if (arr[j]) { idx = j; break; }
        }
        const bmp = arr[idx];
        if (!bmp) return;
        getPreviewCtx(id, bmp.width, bmp.height)?.drawImage(bmp, 0, 0);
        idx = (idx + 1) % arr.length;
    }, 1000 / rate);
}

app.registerExtension({
    name: "GTNodes.LatentPreview",
    async setup() {
        api.addEventListener("gtnodes_latentpreview", ({ detail }) => {
            if (detail?.id == null) return;
            startPreview(String(detail.id), detail.length, detail.rate);
        });

        // stops animation
        api.addEventListener("executing", ({ detail }) => { if (detail == null) stopAll(); });
        api.addEventListener("execution_success", stopAll);
        api.addEventListener("execution_error", stopAll);
        api.addEventListener("execution_interrupted", stopAll);

        // Intercept all frames with b_preview as long as one timer is active, like VHS
        api.addEventListener("b_preview", async (e) => {
            if (Object.keys(timers).length === 0) return; // nothing active: normal preview
            e.preventDefault();
            e.stopImmediatePropagation();
            const buf = await e.detail.slice(0, 24).arrayBuffer();
            const dv = new DataView(buf);
            const index = dv.getUint32(4);
            const idlen = dv.getUint8(8);
            const id = td.decode(buf.slice(9, 9 + idlen));
            if (!frames[id]) return;

            const bmp = await createImageBitmap(e.detail.slice(24));
            const arr = frames[id];
            if (!arr) { bmp.close(); return; } // stops preview while awaiting
            const old = arr[index];
            arr[index] = bmp;
            old?.close?.();
        }, true);
    },
});
