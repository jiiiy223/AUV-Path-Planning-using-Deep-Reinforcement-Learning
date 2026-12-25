import { describe, expect, it } from "vitest";
import { advance, initialRun, position, type Run, type Scene } from "./singleSearch";

const scene: Scene = {
  map_id: "map-00", algorithm: "Greedy", size_m: 5000, cell_m: 100, free_count: 2408,
  rectangles_m: [], currents: [], range_m: 220, effective_range_m: 152.37, time_limit_s: 72000,
  cycle_s: 50, initial_energy_Wh: 8000, target_coverage: 0.95,
};
const first: Run["frame"] = {
  type: "frame", track: [], reason: null, t_s: 0, xy_m: [250, 250], heading_rad: 0,
  energy_left_Wh: 8000, ground_track_m: 0, current_mps: [0, 0], covered_count: 1,
  valid_observations: 1, repeat_observations: 0, new_ij: [[2, 2]], qualified_ij: [[2, 2]],
  action: null, mode: null, planning_s: 0,
};
const next: Run["frame"] = {
  ...first, t_s: 50, xy_m: [350, 250], track: [[1, 252, 250, 0], [50, 350, 250, 0]],
  covered_count: 2, valid_observations: 3, repeat_observations: 1,
  new_ij: [[3, 2]], qualified_ij: [[2, 2], [3, 2]],
};

describe("single-vehicle search playback", () => {
  it("starts with the t=0 scan and holds the initial position until data arrives", () => {
    const run = initialRun(first, scene);
    expect(run.covered).toEqual([[2, 2]]);
    expect(run.history).toEqual([[0, 1]]);
    expect(position(run, 20)).toEqual([0, 250, 250, 0]);
    expect(advance(run)).toBe(run);
  });

  it("previews motion without committing future coverage and only appends new cells", () => {
    const run = initialRun(first, scene);
    run.queue.push(next);
    expect(position(run, 25)).toEqual([25, 300, 250, 0]);
    expect(run.covered).toEqual([[2, 2]]);
    const advanced = advance(run);
    expect(advanced.covered).toEqual([[2, 2], [3, 2]]);
    expect(advanced.history).toEqual([[0, 1], [50, 2]]);
    expect(advanced.trail[advanced.trail.length - 1]).toEqual(next.xy_m);
    expect(advanced.queue).toHaveLength(0);
    expect(run.trail).toEqual([[250, 250]]);
  });

  it.each([-1, 1])("uses actual segment times and the short turn through ±π (sign %i)", sign => {
    const run = initialRun(first, scene);
    const angle = sign * (Math.PI - 0.05);
    run.queue.push({ ...next, track: [[1, 250, 252, angle], [1.5, 249, 252, -angle], ...next.track.slice(1)] });
    const [time, x, y, heading] = position(run, 1.25);
    expect([time, x, y]).toEqual([1.25, 249.5, 252]);
    expect(heading).toBeCloseTo(sign * Math.PI);
    expect(position(run, 100)).toEqual([50, 350, 250, 0]);
  });

  it("accepts a terminal frame without a track or new observation", () => {
    const run = initialRun(first, scene);
    run.queue.push({ ...first, reason: "no_safe_action", qualified_ij: [], new_ij: [] });
    const ended = advance(run);
    expect(ended.frame.reason).toBe("no_safe_action");
    expect(ended.covered).toEqual(run.covered);
    expect(ended.trail).toEqual(run.trail);
    expect(ended.queue).toHaveLength(0);
  });
});
