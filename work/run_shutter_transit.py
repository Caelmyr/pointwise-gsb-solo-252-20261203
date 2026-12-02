#!/usr/bin/env python3
"""Reopenable Motion-over-original-shutter-windows work pack driver.

Runs the complete shutter-transit work card against the native RangePhase
originals in data/shutter-transit-inputs:

  1. Per-aperture gate fill fractions from same-shutter pure references, with
     the original phases, true shutter endpoints and native enclosure.
  2. One ordered entry/exit foreground interval per aperture, reconciling the
     wide (scene-11) and edge-short (scene-12) independent originals.
  3. Mountable one-trigger train delays (pulse-21, pulse-61), actual delay
     verification, full-train near-board coverage and optical path remeasure.
  4. Independent top-view guide clearance on each guide state's own rays.
  5. A single adoption decision with the evidence behind every pending item.

All inputs stay under data/shutter-transit-inputs; this script only writes its
report under work/results.  Run with an isolated interpreter (python -I) and
pass the input and output directories as arguments.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rangephase.native import parse_capture, compact_json, digest
from rangephase import shutter_transit as st


def load_observation(folder, name):
    path = Path(folder) / f'{name}.zip'
    payload = path.read_bytes()
    return payload, parse_capture(payload)


def jsonable(value):
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', default='data/shutter-transit-inputs')
    parser.add_argument('--output-dir', default='work/results')
    arguments = parser.parse_args()

    input_dir = Path(arguments.input_dir)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    workcard = json.loads((input_dir / 'work-card.json').read_text())

    payloads, captures = {}, {}
    for name in ('scene-11', 'scene-12', 'pulse-21', 'pulse-61',
                 'guide-21', 'guide-22', 'guide-23', 'guide-61', 'guide-62', 'guide-63'):
        payload, capture = load_observation(input_dir, name)
        payloads[name] = payload
        captures[name] = capture

    report = {
        'work_card': workcard,
        'input_originals': {name: {'file': f'{name}.zip', 'sha256': digest(payloads[name]),
                                   'title': captures[name].title,
                                   'native_gate_count': len(captures[name].gates['camera'])}
                            for name in payloads},
        'phase_correction': 'off',
        'time_unit': 'milliseconds relative to each recorded physical trigger',
    }

    # 1-2. Per-aperture fill fractions and ordered transit intervals.
    apertures = {}
    for aperture_name in ('first_aperture', 'second_aperture'):
        rows, solution = st.aperture_transit(captures['scene-11'], captures['scene-12'],
                                             workcard, aperture_name)
        apertures[aperture_name] = {
            'gate_fill_readings': [row.public() for row in rows],
            'ordered_transit': solution.public(),
        }
    report['aperture_transits'] = apertures

    # 3. Real one-trigger trains: delays, coverage and front optical paths.
    pulses = {name: captures[name] for name in ('pulse-21', 'pulse-61')}
    solutions = {name: st.solve_interval(
        st.aperture_transit(captures['scene-11'], captures['scene-12'], workcard, name)[0],
        workcard['model']['reasonable_gate_fraction_error'],
        workcard['model']['timing_allowance_ms'])
        for name in ('first_aperture', 'second_aperture')}
    delay_table, delays_in_card, common_delays = st.delay_candidates(workcard, solutions, pulses)
    train_records = {name: st.train_window_record(capture, workcard)
                     for name, capture in pulses.items()}
    report['real_train'] = {
        'one_trigger_only': True,
        'fixed_full_round_duration_ms': workcard['one_real_train']['duration_ms'],
        'mountable_trigger_delays_ms': delays_in_card,
        'work_card_example_delay_check': {
            name.removesuffix('.zip'): {
                'work_card_example_delay_ms': example_delay,
                'measured_first_gate_start_ms': delays_in_card[name.removesuffix('.zip')],
                'matches_actual_clock': bool(
                    abs(delays_in_card[name.removesuffix('.zip')] - example_delay) < 1e-9),
            }
            for name, example_delay in workcard['one_real_train']['examples'].items()},
        'delay_coverage_table': delay_table,
        'single_delay_covering_both_apertures': common_delays,
        'pulse_window_records': train_records,
    }

    # 4. Independent orthogonal guide clearances on each guide state's own rays.
    guide_pairings = workcard['independent_guide']['example_pairings']
    guide_results = {}
    for pulse_name, guide_files in guide_pairings.items():
        guide_names = [item.removesuffix('.zip') for item in guide_files]
        guide_results[pulse_name.removesuffix('.zip')] = {
            guide_name: st.guide_clearance(captures[guide_name], workcard)
            for guide_name in guide_names}
    report['guide_clearances'] = guide_results

    # 5. Adoption decision.
    adopted = decide_adoption(workcard, apertures, delay_table, train_records, guide_results)
    report['adoption'] = adopted

    output = output_dir / 'shutter-transit-workpack.json'
    output.write_bytes(compact_json(jsonable(report)))
    readable = output_dir / 'shutter-transit-workpack.pretty.json'
    readable.write_text(json.dumps(jsonable(report), indent=2, ensure_ascii=False))
    print(f'wrote {output} and {readable}')
    print(json.dumps(jsonable(adopted), indent=2, ensure_ascii=False))


def decide_adoption(workcard, apertures, delay_table, train_records, guide_results):
    allowance = workcard['model']['timing_allowance_ms']
    near_low, near_high = workcard['one_real_train']['adopted_foreground_range_m']
    clearance_low, clearance_high = workcard['independent_guide']['admissible_guide_clearance_m']

    def train_covers(pulse_name, aperture_name):
        entry = delay_table[pulse_name][aperture_name]
        return entry['whole_train_inside_near_dwell']

    decisions = []
    for pulse_name in ('pulse-21', 'pulse-61'):
        record = train_records[pulse_name]
        for aperture_name in ('first_aperture', 'second_aperture'):
            window = record['apertures'][aperture_name]
            covers = train_covers(pulse_name, aperture_name)
            near_signed = (window['all_valid_pixels_in_foreground_band']
                           and record['diversity_satisfied'])
            decisions.append({
                'pulse_visit': pulse_name, 'aperture': aperture_name,
                'trigger_delay_ms': delay_table[pulse_name][aperture_name]['trigger_delay_ms'],
                'full_train_inside_proven_near_dwell': covers,
                'phase_band_diversity_satisfied': record['diversity_satisfied'],
                'all_valid_pixels_inside_foreground_band': window['all_valid_pixels_in_foreground_band'],
                'median_slant_range_m': window['median_slant_range_m'],
                'adopted_foreground_band_m': [near_low, near_high],
                'eligible_to_sign_near_distance': bool(covers and near_signed),
            })

    common = [pulse_name for pulse_name in ('pulse-21', 'pulse-61')
              if all(train_covers(pulse_name, aperture)
                     for aperture in ('first_aperture', 'second_aperture'))]
    adopted_pulse = None
    for pulse_name in ('pulse-21', 'pulse-61'):
        eligible = [row for row in decisions
                    if row['pulse_visit'] == pulse_name and row['eligible_to_sign_near_distance']]
        admissible_guides = [name for name, result in guide_results[pulse_name].items()
                             if result['verdict'] == 'admissible']
        if eligible and admissible_guides:
            adopted_pulse = pulse_name
            adopted_aperture = eligible[0]['aperture']
            break

    result = {
        'candidate_decisions': decisions,
        'single_real_delay_covers_both_apertures': bool(common),
        'timing_allowance_ms': allowance,
    }
    if adopted_pulse is None:
        result['verdict'] = 'pending-evidence'
        return result

    adopted_guide = next(name for name, item in guide_results[adopted_pulse].items()
                         if item['verdict'] == 'admissible')
    guide = guide_results[adopted_pulse][adopted_guide]
    other_aperture = 'second_aperture' if adopted_aperture == 'first_aperture' else 'first_aperture'
    other_window = train_records[adopted_pulse]['apertures'][other_aperture]
    result.update({
        'verdict': 'accepted',
        'adopted_pulse_visit': adopted_pulse,
        'adopted_trigger_delay_ms': delay_table[adopted_pulse][adopted_aperture]['trigger_delay_ms'],
        'signed_aperture': adopted_aperture,
        'signed_near_slant_range_m': train_records[adopted_pulse]['apertures'][adopted_aperture]['median_slant_range_m'],
        'other_aperture': other_aperture,
        'other_aperture_not_signed_reason': (
            'its full train does not lie inside its proven near-board dwell; '
            f"median range {other_window['median_slant_range_m']:.4f} m is the far background, "
            'and a background-occupied gate cannot be replaced by a partial foreground gate'),
        'adopted_guide_visit': adopted_guide,
        'adopted_guide_clearance_m': guide['clearance_m'],
        'admissible_guide_clearance_m': [clearance_low, clearance_high],
        'all_guide_states': {
            name: {'verdict': item['verdict'], 'clearance_m': item['clearance_m'],
                   'out_of_limit_window_ltrb': item.get('out_of_limit_window_ltrb'),
                   'reason': item.get('reason')}
            for name, item in guide_results[adopted_pulse].items()},
    })
    return result


if __name__ == '__main__':
    main()
