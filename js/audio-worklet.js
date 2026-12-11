/* =======================================================================
 * AudioWorkletProcessor for low-latency microphone capture (~21 ms hops).
 * Runs off the main thread so MediaPipe + Canvas/WebGL rendering never
 * starve audio capture on mobile browsers or Android WebView.
 * ===================================================================== */

class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const hop = (options && options.processorOptions && options.processorOptions.hopSize) || 1024;
    this.hopSize = Math.max(128, hop);
    this.buf = new Float32Array(this.hopSize);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length) return true;
    const ch = input[0];
    if (!ch || !ch.length) return true;

    let i = 0;
    while (i < ch.length) {
      const take = Math.min(ch.length - i, this.hopSize - this.offset);
      this.buf.set(ch.subarray(i, i + take), this.offset);
      this.offset += take;
      i += take;

      if (this.offset >= this.hopSize) {
        const out = this.buf;
        this.port.postMessage(out, [out.buffer]);
        this.buf = new Float32Array(this.hopSize);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
