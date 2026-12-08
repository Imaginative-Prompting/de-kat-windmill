// A pull raises the weighted vangbalk. Its hook can carry the raised lever after the hand lets go.
export class BrakeRope {
  private handLift = 0;
  private hooked = false;

  get lift() { return this.hooked ? 1 : this.handLift; }

  pull(lift = 1) {
    if (!Number.isFinite(lift) || lift < 0 || lift > 1) throw new RangeError("brake lift must be 0 to 1");
    this.handLift = lift;
  }

  hook() {
    if (this.handLift !== 1) return false;
    this.hooked = true;
    this.handLift = 0;
    return true;
  }

  unhook() {
    // Take the weight in hand before lifting the lever off its hook.
    if (!this.hooked || this.handLift !== 1) return false;
    this.hooked = false;
    return true;
  }

  release() { this.handLift = 0; }

  setLift(value: number) {
    // Direct lever-position control performs the same unseating motion if needed.
    if (this.hooked && value < 1) { this.pull(); this.unhook(); }
    this.pull(value);
  }

  snapshot() {
    return { lift: this.lift, handLift: this.handLift, hooked: this.hooked };
  }
}
