export class FramePacer {
    /** Display refresh rate estimated from the median callback interval. */
    refreshHz = 60;
    private readonly intervals: number[] = [];
    private lastRefresh = 0;
    private refreshes = 0;
    private due = 0;

    /** Call once per animation callback to decide whether to draw at the target cadence. */
    shouldRender(now: number, fps: number): boolean {
        if (this.lastRefresh > 0) {
            this.intervals.push(now - this.lastRefresh);
            if (this.intervals.length > 120) {
                this.intervals.shift();
            }
            if (this.refreshes % 30 === 0 && this.intervals.length >= 15) {
                const sorted = [...this.intervals].sort((a, b) => a - b);
                this.refreshHz = 1000 / sorted[sorted.length >> 1];
            }
        }
        this.lastRefresh = now;
        this.refreshes++;

        const interval = 1000 / fps;
        // Allow half a refresh period of slack to absorb callback jitter.
        const slack = 500 / this.refreshHz;
        if (now + slack < this.due) {
            return false;
        }
        // Resynchronize after a slow frame or a paused tab.
        this.due = now - this.due > interval ? now + interval : this.due + interval;
        return true;
    }
}
