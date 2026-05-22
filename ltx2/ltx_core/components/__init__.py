from pkgutil import extend_path as _extend_path
__path__ = _extend_path(__path__, __name__)

"""
Diffusion pipeline components.
Submodules:
    diffusion_steps - Diffusion stepping algorithms (EulerDiffusionStep)
    guiders         - Guidance strategies (CFGGuider, STGGuider, APG variants)
    noisers         - Noise samplers (GaussianNoiser)
    patchifiers     - Latent patchification (VideoLatentPatchifier, AudioPatchifier)
    protocols       - Protocol definitions (Patchifier, etc.)
    schedulers      - Sigma schedulers (LTX2Scheduler, LinearQuadraticScheduler)
"""
