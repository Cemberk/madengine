"""image_spec selecting one of MAD's images (framework / image): MAD's Dockerfile and the build
arguments MAD's rocm.py checks, never a generated Dockerfile; MAD's verdict recorded after the build;
and madengine's own compatibility data laid under a checkout's compat/rocm.yaml.

The MAD checkout is tests/fixtures/mad_checkout (copies of MAD's files; see its README).
"""

import os
import shutil
from unittest.mock import MagicMock, patch

import pytest
import yaml

from madengine.execution import image_spec
from madengine.execution.docker_builder import DockerBuilder
from madengine.execution.image_spec import ImageSpecError

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fixtures", "mad_checkout")
with open(os.path.join(FIXTURE, "compat", "rocm.yaml")) as _f:
    MATRIX = yaml.safe_load(_f)
IMAGES = MATRIX["releases"]["10.0"]["frameworks"]["vllm"]["images"]
V33, V34 = IMAGES["vllm-0.33"]["base"], IMAGES["vllm-0.34"]["base"]


@pytest.fixture
def mad(tmp_path, monkeypatch):
    root = tmp_path / "mad"
    shutil.copytree(FIXTURE, root)
    monkeypatch.chdir(root)
    monkeypatch.delenv("MODEL_DIR", raising=False)
    return root


def plan(spec, gfx=None):
    return image_spec.resolve(spec, "AMD", gfx, name="m")


class TestMadImage:
    def test_the_default_stack(self, mad):
        p = plan({"framework": "vllm"})
        assert p.dockerfile_prefix == "docker/vllm"                     # MAD's Dockerfile, not a generated one
        assert p.build_args["BASE_DOCKER"] == V33                       # the Dockerfile's default
        assert p.build_args["IMAGE"] == "vllm-0.33"                     # the stack MAD reads from that base
        assert p.resolved["verified"].startswith("VERIFIED")
        assert not os.path.exists(mad / ".madengine")

    def test_a_named_image_on_its_own_base(self, mad):
        p = plan({"framework": "vllm", "image": "vllm-0.34"})
        assert (p.build_args["BASE_DOCKER"], p.build_args["IMAGE"], p.build_args["ROCM"]) == (V34, "vllm-0.34", "10.0")
        assert p.resolved["components"]["vllm"].startswith("0.34.0")
        assert "MAD_SYSTEM_GPU_ARCHITECTURE" not in p.build_args          # none needed for wheels

    def test_its_wheels_on_a_plain_os_for_another_gpu(self, mad):
        p = plan({"framework": "vllm", "image": "vllm-0.34", "base": "os", "gpu_arch": "gfx1201"})
        assert p.build_args["BASE_DOCKER"] == image_spec.OS_BASE
        assert p.build_args["MAD_SYSTEM_GPU_ARCHITECTURE"] == "gfx1201"
        assert p.resolved["verified"].startswith("NOT VERIFIED")        # no entry for gfx1201

    def test_the_gpu_from_the_build(self, mad):
        """--target-archs and MAD_SYSTEM_GPU_ARCHITECTURE reach the plan when the spec names none."""
        assert plan({"framework": "vllm", "image": "vllm-0.34", "base": "os"}, "gfx950"
                    ).build_args["MAD_SYSTEM_GPU_ARCHITECTURE"] == "gfx950"

    def test_one_component_replaced(self, mad):
        p = plan({"framework": "vllm", "image": "vllm-0.34", "components": {"amd-aiter": "amd-aiter==0.1.30"}})
        assert p.build_args["AITER"] == "amd-aiter==0.1.30"
        assert p.resolved["verified"].startswith("NOT VERIFIED")

    def test_refusals(self, mad):
        for spec, match in (
            ({"framework": "nope"}, "not one of MAD's"),
            ({"framework": "vllm", "image": "vllm-0.1"}, "no release"),
            ({"framework": "vllm", "image": "vllm-0.34", "python": "3.12"}, "compose an image"),
            ({"framework": "vllm", "image": "vllm-0.34", "components": {"mori": "x"}}, "no step for it"),
            # another stack's image as the base would mix two stacks: MAD's own check refuses it
            ({"framework": "vllm", "image": "vllm-0.34", "base": V33}, "another stack"),
        ):
            with pytest.raises(ImageSpecError, match=match):
                plan(spec)

    def test_without_a_mad_checkout(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ImageSpecError, match="MAD checkout"):
            plan({"framework": "vllm"})


class TestMatrixLayers:
    def test_madengine_data_under_the_checkout(self, mad):
        m = image_spec.load_matrix(str(mad))
        assert m["releases"]["10.0"]["frameworks"]["vllm"]["images"] == IMAGES    # MAD's recipes
        assert m["releases"]["10.0"]["default_install"] == "therock"               # madengine's data
        assert {"therock_stable", "vllm-0.34.0-rocm100"} <= set(m["indexes"])

    def test_the_checkout_wins(self, mad, tmp_path, monkeypatch):
        default = tmp_path / "default.yaml"
        default.write_text(yaml.safe_dump({"indexes": {"therock_stable": "https://elsewhere/"}}))
        monkeypatch.setattr(image_spec, "DEFAULT_MATRIX", str(default))
        assert image_spec.load_matrix(str(mad))["indexes"]["therock_stable"] == MATRIX["indexes"]["therock_stable"]


class TestBuilder:
    def _builder(self, ctx, sh):
        context = MagicMock()
        context.ctx = ctx
        console = MagicMock()
        console.sh.side_effect = sh
        builder = DockerBuilder(context, console)
        builder.rich_console = MagicMock()
        return builder, console

    def test_context_is_the_mad_root(self, mad):
        builder, _ = self._builder({}, lambda cmd, **kw: "")
        assert builder.get_context_path({"name": "m", "image_spec": {"framework": "vllm"}}) == "."

    def test_builds_mads_dockerfile_and_records_its_verdict(self, mad):
        verdict = "# VERIFIED: the vLLM 0.34.0 release image"

        def sh(cmd, **kw):
            if cmd.startswith("ls docker/vllm"):
                return "docker/vllm.ubuntu.amd.Dockerfile"
            if cmd.startswith("docker run --rm --entrypoint sh") and "rocm.env" in cmd:
                return verdict
            return ""

        builder, console = self._builder({}, sh)
        builder.context.filter = lambda d: d
        card = {"name": "m", "image_spec": {"framework": "vllm", "image": "vllm-0.34"}}
        assert builder._get_dockerfiles_for_model(card) == ["docker/vllm.ubuntu.amd.Dockerfile"]
        with patch.object(builder, "_local_image_size_bytes", return_value=None):
            info = builder.build_image(card, "docker/vllm.ubuntu.amd.Dockerfile")
        cmd = next(c.args[0] for c in console.sh.call_args_list if c.args[0].startswith("docker build"))
        assert f"--build-arg BASE_DOCKER={V34}" in cmd and "--build-arg IMAGE=vllm-0.34" in cmd
        assert cmd.rstrip().endswith(" .")                               # the MAD root as context
        assert "MAD_BUILD_PLAN" not in cmd                                # MAD's Dockerfile takes no such argument
        assert info["mad_verified"] == verdict[2:]
        assert info["build_plan"]["resolved"]["image"] == "vllm-0.34"

    def test_card_build_args_still_win(self, mad):
        def sh(cmd, **kw):
            return ""
        builder, console = self._builder({"docker_build_arg": {"BASE_DOCKER": "my/base:1"}}, sh)
        card = {"name": "m", "image_spec": {"framework": "vllm", "image": "vllm-0.34", "base": "os"}}
        with patch.object(builder, "_local_image_size_bytes", return_value=None):
            info = builder.build_image(card, "docker/vllm.ubuntu.amd.Dockerfile")
        cmd = next(c.args[0] for c in console.sh.call_args_list if c.args[0].startswith("docker build"))
        assert "--build-arg BASE_DOCKER=my/base:1" in cmd
        assert "BASE_DOCKER" in info["build_plan"]["overridden_args"]


class TestVerdict:
    def test_reads_the_status_line(self):
        console = MagicMock()
        console.sh.return_value = "# NOT VERIFIED: the image differs from the verified one: amd-aiter 0.1.30"
        assert image_spec.read_mad_verdict(console, "img").startswith("NOT VERIFIED: the image differs")

    def test_none_without_one(self):
        console = MagicMock()
        console.sh.return_value = ""
        assert image_spec.read_mad_verdict(console, "img") is None


class TestBuildOnCompute:
    """--build-on-compute builds with the same context as a local build: MAD's framework
    Dockerfiles read compat/ and scripts/ from the MAD root."""

    def run(self, mad, card):
        import json

        from madengine.orchestration.build_orchestrator import BuildOrchestrator

        orch = BuildOrchestrator.__new__(BuildOrchestrator)
        orch.args = MagicMock()
        orch.console = MagicMock()
        orch.rich_console = MagicMock()
        orch.context = MagicMock()
        orch.context.ctx = {}
        orch.additional_context = {"slurm": {"partition": "gpu", "time": "01:00:00"}}
        orch._original_user_slurm_keys = set()
        orch.credentials = {}
        manifest_path = mad / "build_manifest.json"
        base = {"scripts": "run.sh", "n_gpus": "-1", "tags": ["t"], "env_vars": {},
                "slurm": {"partition": "gpu", "time": "01:00:00"}, "distributed": {"launcher": "slurm_multi"}}
        with patch("madengine.orchestration.build_orchestrator.DiscoverModels") as dm:
            dm.return_value.run.return_value = [dict(base, **card)]
            with patch("subprocess.run") as run:
                run.return_value = MagicMock(returncode=0)
                orch._execute_build_on_compute(registry="localhost:5000/repo", manifest_output=str(manifest_path))
        return json.loads(manifest_path.read_text()), (mad / "madengine_build_job.sh").read_text()

    def test_a_framework_card(self, mad):
        _, script = self.run(mad, {"name": "w/fw", "dockerfile": "docker/vllm", "dockercontext": "."})
        assert "-f docker/vllm.ubuntu.amd.Dockerfile . 2>&1" in script

    def test_a_mad_image_spec(self, mad):
        manifest, script = self.run(mad, {"name": "w/img", "image_spec": {"framework": "vllm", "image": "vllm-0.34"}})
        assert "-f docker/vllm.ubuntu.amd.Dockerfile . 2>&1" in script
        assert f"--build-arg BASE_DOCKER={V34}" in script
        assert manifest["built_images"]["w/img"]["build_plan"]["resolved"]["image"] == "vllm-0.34"
