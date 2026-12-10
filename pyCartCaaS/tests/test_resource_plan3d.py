"""Allocation arithmetic, thin-slab guards and upward measured calibration."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pycartcaas.core3d.resource_plan import (
    GIB, MIB, MemoryAssumptions, assess_measured_peaks, calibrate_peak_model,
    plan_resources, refine_case, refinement_scaling, write_recommended_configs,
)


def case():
    return {"case": "rotor_ns", "config": {"nx": 64, "ny": 48, "nz": 48,
        "length_x": 8., "length_y": 6., "length_z": 6., "ns_flag": 1,
        "reference_length": .45, "reynolds": 200., "sponge_cells": 7,
        "filter_sigma": .01, "dc_filter_enabled": True, "compile_rhs": True,
        "viscous_scheme": "direct_laplacian"},
        "geometry": {"type": "rotor", "blades": 3, "radius": 1., "root_radius": .2, "chord": .45},
        "surface_edge": .14375, "omega": [0., 0., .24], "filter_reference_dt": .01,
        "ib_distribution_flag": 105, "end_time": 120.}


class ResourcePlanningTests(unittest.TestCase):
    def test_refining_new_oblique_channel_preserves_pml_and_strip_traffic(self):
        spec=case()
        cfg=spec['config']
        cfg.pop('sponge_cells',None)
        cfg.pop('sponge_strength',None)
        cfg.update(periodic_axes=['y','z'],freestream_velocity=[.3,.1,-.2])
        refined=refine_case(spec,2)['config']
        self.assertEqual(refined['boundary_condition'],'nonlinear_pml')
        self.assertEqual(refined['pml_cells'],12)
        plan=plan_resources(spec,2)
        self.assertTrue(plan['pml_auxiliary_halo_exchange'])
        self.assertEqual(plan['per_rank'][0]['pml_auxiliary_send_bytes_per_rhs'],2*2*6*6*cfg['ny']*5*8)

    def test_pml_auxiliary_memory_is_owned_and_does_not_add_halo_traffic(self):
        legacy=case();pml=deepcopy(legacy)
        pml['config'].update(boundary_condition='nonlinear_pml',pml_cells=7)
        old=plan_resources(legacy,8);new=plan_resources(pml,8)
        self.assertEqual(new['outputs']['global_restart_state_bytes_uncompressed'],4*new['outputs']['global_q_bytes_per_checkpoint_uncompressed'])
        self.assertFalse(new['pml_auxiliary_halo_exchange'])
        for left,right in zip(old['per_rank'],new['per_rank']):
            self.assertEqual(left['halo_send_bytes_per_exchange'],right['halo_send_bytes_per_exchange'])
            self.assertEqual(right['components_bytes']['owned_sponge'],0)
            self.assertEqual(right['components_bytes']['owned_pml_auxiliary'],3*right['components_bytes']['conservative_q'])
            self.assertGreater(right['estimated_peak_device_bytes'],left['estimated_peak_device_bytes'])
            self.assertLessEqual(right['checkpoint_host_scratch_bytes_envelope'],128*MIB)
        refined=refine_case(pml,2)
        self.assertEqual(refined['config']['pml_cells'],14)
        energy=deepcopy(pml);energy['config']['viscous_scheme']='energy_stable'
        stable=plan_resources(energy,8)
        self.assertEqual(sum(stable['padded_scalar_field_counts'].values())-
                         sum(new['padded_scalar_field_counts'].values()),35)
        self.assertEqual(stable['energy_stable_liveness']['extra_padded_scalars'],35)
        eager=deepcopy(energy);eager['config']['compile_rhs']=False
        eager_plan=plan_resources(eager,8)
        self.assertEqual(sum(eager_plan['padded_scalar_field_counts'].values())-
                         sum(new['padded_scalar_field_counts'].values()),75)
        self.assertEqual(eager_plan['energy_stable_liveness']['extra_padded_scalars'],75)
        for left,right in zip(stable['per_rank'],eager_plan['per_rank']):
            self.assertEqual(left['budget_bytes'],right['budget_bytes'])
            self.assertEqual(left['components_bytes']['owned_pml_auxiliary'],right['components_bytes']['owned_pml_auxiliary'])
            self.assertLess(left['estimated_peak_device_bytes'],right['estimated_peak_device_bytes'])
        self.assertNotEqual(stable['execution_fingerprint'],eager_plan['execution_fingerprint'])
        self.assertNotEqual(stable['execution_fingerprint'],new['execution_fingerprint'])

    def test_owned_padded_halo_and_output_arithmetic(self):
        p = plan_resources(case(), 8)
        first, middle = p["per_rank"][0], p["per_rank"][3]
        self.assertEqual(first["owned_z_layers"], 6)
        self.assertEqual(first["padded_z_layers"], 18)
        self.assertEqual(first["owned_cells"], 64 * 48 * 6)
        self.assertEqual(sum(p["padded_scalar_field_counts"].values()), 80)
        self.assertEqual(first["components_bytes"]["conservative_q"], 5 * 8 * 64 * 48 * 6)
        self.assertEqual(first["ghost_cells_over_owned"], 2.)
        self.assertEqual(first["halo_send_bytes_per_exchange"], 6 * 64 * 48 * 5 * 8)
        self.assertEqual(middle["halo_send_bytes_per_exchange"], 2 * first["halo_send_bytes_per_exchange"])
        self.assertEqual(p["outputs"]["global_q_bytes_per_checkpoint_uncompressed"], 5 * 8 * 64 * 48 * 48)
        self.assertTrue(p["eligible_to_launch"])
        self.assertFalse(p["outputs"]["default_full_field_gather"])

    def test_remainder_load_distribution_and_periodic_faces(self):
        spec = case()
        spec["config"]["nz"] = 51
        spec["config"]["periodic_axes"] = ["z"]
        p = plan_resources(spec, 8)
        layers = [r["owned_z_layers"] for r in p["per_rank"]]
        self.assertEqual(layers, [7, 7, 7, 6, 6, 6, 6, 6])
        self.assertEqual(sum(layers), 51)
        self.assertEqual(p["per_rank"][-1]["owned_z_stop"], 51)
        self.assertEqual(p["per_rank"][0]["halo_send_bytes_per_exchange"], p["per_rank"][3]["halo_send_bytes_per_exchange"])

    def test_refinement_preserves_physics_and_reports_kernel_change(self):
        original = case()
        refined = refine_case(original, 4, end_time=5.)
        self.assertEqual(refined["config"]["nx"], 256)
        self.assertEqual(refined["config"]["reynolds"], original["config"]["reynolds"])
        self.assertEqual(refined["geometry"], original["geometry"])
        self.assertEqual(refined["config"]["sponge_cells"], 28)
        self.assertEqual(refined["surface_edge"], 1.15 * .03125)
        self.assertEqual(refined["filter_reference_dt"], original["filter_reference_dt"])
        self.assertIn("ib_distribution_flag", refined["resource_planning"]["explicit_numerical_changes_from_baseline"])
        self.assertFalse(refined["config"]["compile_rhs"])
        self.assertEqual(original["config"]["nx"], 64)
        scaling = refinement_scaling(2)
        self.assertEqual(scaling["volume_cells_ratio"], 8)
        self.assertEqual(scaling["fluid_cell_updates_same_time_acoustic_ratio"], 16)
        self.assertEqual(scaling["fluid_cell_updates_same_time_viscous_ratio"], 32)

    def test_sparse_root_surface_memory_is_not_divided_by_world_size(self):
        p1, p8 = plan_resources(case(), 1), plan_resources(case(), 8)
        self.assertEqual(p1["surface"]["root_host_peak_envelope_bytes"], p8["surface"]["root_host_peak_envelope_bytes"])
        self.assertFalse(p8["surface"]["dense_surface_matrix_allocated"])
        self.assertEqual(p8["surface"]["pose_cache_entries"], 2)

    def test_hardware_order_and_budget_refusal(self):
        hardware = {"source": "local rank device measurements", "gpus": [
            {"index": 7-r, "total_bytes": 183359 * MIB, "free_bytes": 128 * MIB} for r in range(8)]}
        p = plan_resources(case(), 8, hardware=hardware)
        self.assertFalse(p["eligible_to_launch"])
        self.assertEqual(len(p["launch_block_reasons"]), 8)
        self.assertEqual(p["per_rank"][0]["gpu_index"], 7)
        self.assertTrue(all(r["budget_bytes"] == 0 for r in p["per_rank"]))

    def test_calibration_only_increases_envelope_and_requires_all_measured_ranks(self):
        spec = case()
        p = plan_resources(spec, 8)
        observations = [{"rank": r["rank"], "max_memory_allocated_bytes": 2 * r["model_tensor_bytes"],
                         "max_memory_reserved_bytes": 2 * r["model_tensor_bytes"] + 3 * GIB} for r in p["per_rank"]]
        calibration = calibrate_peak_model(p, observations)
        self.assertGreaterEqual(calibration["tensor_multiplier"], 2.4)
        self.assertGreater(calibration["workspace_reserve_bytes"], 3 * GIB)
        refined_plan = plan_resources(spec, 8, calibration=calibration)
        self.assertGreater(refined_plan["maximum_estimated_peak_device_bytes"], p["maximum_estimated_peak_device_bytes"])
        self.assertEqual(assess_measured_peaks(p, observations[:1])["status"], "measured_budget_incomplete")
        self.assertEqual(assess_measured_peaks(p, observations)["status"], "measured_budget_passed")
        bad = deepcopy(observations)
        bad[-1]["max_memory_reserved_bytes"] = p["per_rank"][-1]["budget_bytes"] + 1
        self.assertEqual(assess_measured_peaks(p, bad)["status"], "measured_budget_failed")

    def test_thin_slab_halo_and_invalid_models_rejected(self):
        spec = case()
        with self.assertRaisesRegex(ValueError, "six"):
            plan_resources(spec, 8, halo_width=3)
        spec["config"]["nz"] = 40
        with self.assertRaisesRegex(ValueError, "own at least"):
            plan_resources(spec, 8)
        with self.assertRaises(ValueError):
            MemoryAssumptions(allocator_multiplier=.5)
        with self.assertRaises(ValueError):
            MemoryAssumptions(scalar_bytes=4)

    def test_recommendations_prepare_short_and_research_files_without_flow(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            configs = target / "examples/three_dimensional/configs"
            configs.mkdir(parents=True)
            for name in ("sphere_re800_production", "car_full", "rotor_euler_full", "rotor_ns_full"):
                shutil.copyfile(project / "examples/three_dimensional/configs" / f"{name}.json", configs / f"{name}.json")
            report = write_recommended_configs(target)
            self.assertEqual(len(report["recommendations"]), 12)
            public = list((configs / "multigpu").glob("*.json"))
            self.assertEqual(len(public), 12)
            durations = {json.loads(p.read_text())["end_time"] for p in public}
            self.assertEqual(durations, {5., 120.})
            self.assertFalse(list(target.rglob("flow.npz")))
            self.assertTrue((target / "docs/MULTIGPU_RESOURCE_PLAN.md").is_file())


if __name__ == "__main__":
    unittest.main()
