"""Use owned Apptainer root filesystems with the native Harbor execution loop."""

from pathlib import Path

from harbor.environments.singularity.singularity import SingularityEnvironment


class RootlessEnvironment(SingularityEnvironment):
    @property
    def _is_sif_image(self):
        # Directory images preserve host-user ownership with a single UID mapping.
        return super()._is_sif_image or bool(self._docker_image and Path(self._docker_image).is_dir())
