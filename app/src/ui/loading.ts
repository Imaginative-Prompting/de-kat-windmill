// The loading screen's bar (release 8, design note of 1 Dec: a slow load is fine, hidden behind the loading
// screen). The screen holds until the first view is complete; its bar is the stages in turn, each its share of the
// width, each moving by real bytes (or, for the hidden warm pass, by views prepared), and it only ever moves forward.

export interface LoadStage {
  id: string;
  /** Its share of the bar (any units; the stages' weights are normalised). */
  weight: number;
}

export class LoadProgress {
  private readonly stages: LoadStage[];
  private readonly frac = new Map<string, number>();
  private shown = 0;

  constructor(stages: LoadStage[]) {
    this.stages = stages;
  }

  /** A stage's own progress, 0..1 (done / total; a total of 0 counts as not started). Returns the bar's new position. */
  set(id: string, done: number, total = 1): number {
    const f = total > 0 ? Math.min(1, Math.max(0, done / total)) : 0;
    this.frac.set(id, Math.max(this.frac.get(id) ?? 0, f));
    return this.value;
  }

  /** The bar, 0..1: every stage's share times its progress, never less than it was. */
  get value(): number {
    const sum = this.stages.reduce((a, s) => a + s.weight, 0) || 1;
    const now = this.stages.reduce((a, s) => a + s.weight * (this.frac.get(s.id) ?? 0), 0) / sum;
    this.shown = Math.max(this.shown, now);
    return this.shown;
  }
}

/** "2.1 of 3.5 MB": bytes as the screen says them. */
export function megabytes(done: number, total: number): string {
  const mb = (b: number) => (b / 1e6).toFixed(b >= 1e7 ? 0 : 1);
  return `${mb(done)} of ${mb(total)} MB`;
}
