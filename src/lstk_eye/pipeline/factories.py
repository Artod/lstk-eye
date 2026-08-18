"""Construct pipeline stages from config.

Heavy dependencies (faster-whisper, ultralytics) are imported lazily inside
the matching branch, so the mock profile and the test suite never touch them.
A missing optional dependency surfaces as DependencyError with the exact
install command.
"""

from lstk_eye.config import AppConfig
from lstk_eye.errors import ConfigError, DependencyError
from lstk_eye.pipeline.interfaces import Planner, RelocalizerFactory, Segmenter, SpeechToText


def create_stt(cfg: AppConfig) -> SpeechToText:
    backend = cfg.stt.backend
    if backend == "mock":
        from lstk_eye.pipeline.stt.mock import MockSpeechToText

        return MockSpeechToText()
    if backend == "mlx":
        try:
            from lstk_eye.pipeline.stt.mlx import MlxWhisperSpeechToText
        except ImportError as e:
            raise DependencyError(
                "mlx-whisper is not installed (needed for stt.backend=mlx, macOS only)",
                install_hint='pip install "lstk-eye[mlx]"',
            ) from e
        return MlxWhisperSpeechToText(cfg.stt)
    if backend == "whisper":
        try:
            from lstk_eye.pipeline.stt.whisper import WhisperSpeechToText
        except ImportError as e:
            raise DependencyError(
                "faster-whisper is not installed (needed for stt.backend=whisper)",
                install_hint='pip install "lstk-eye[stt]"',
            ) from e
        return WhisperSpeechToText(cfg.stt)
    raise ConfigError(f"unknown stt backend: {backend}")


def create_segmenter(cfg: AppConfig) -> Segmenter:
    backend = cfg.segmenter.backend
    if backend == "mock":
        from lstk_eye.pipeline.segmentation.mock import MockSegmenter

        return MockSegmenter(cfg.segmenter)
    if backend == "fastsam":
        try:
            from lstk_eye.pipeline.segmentation.fastsam import FastSAMSegmenter
        except ImportError as e:
            raise DependencyError(
                "ultralytics is not installed (needed for segmenter.backend=fastsam)",
                install_hint='pip install "lstk-eye[seg]"',
            ) from e
        return FastSAMSegmenter(cfg.segmenter)
    raise ConfigError(f"unknown segmenter backend: {backend}")


def create_planner(cfg: AppConfig) -> Planner:
    backend = cfg.planner.backend
    if backend == "mock":
        from lstk_eye.pipeline.planner.mock import MockPlanner

        return MockPlanner()
    if backend == "anthropic":
        from lstk_eye.pipeline.planner.anthropic_planner import AnthropicPlanner

        return AnthropicPlanner(cfg.planner)
    if backend == "gemini":
        try:
            from lstk_eye.pipeline.planner.gemini_planner import GeminiPlanner
        except ImportError as e:
            raise DependencyError(
                "google-genai is not installed (needed for planner.backend=gemini)",
                install_hint='pip install "lstk-eye[gemini]"',
            ) from e
        return GeminiPlanner(cfg.planner)
    if backend == "openai":
        try:
            from lstk_eye.pipeline.planner.openai_planner import OpenAIPlanner
        except ImportError as e:
            raise DependencyError(
                "openai is not installed (needed for planner.backend=openai)",
                install_hint='pip install "lstk-eye[openai]"',
            ) from e
        return OpenAIPlanner(cfg.planner)
    if backend == "claude-cli":
        from lstk_eye.pipeline.planner.claude_cli import ClaudeCliPlanner

        return ClaudeCliPlanner(cfg.planner)
    raise ConfigError(f"unknown planner backend: {backend}")


def create_relocalizer(cfg: AppConfig) -> RelocalizerFactory:
    from lstk_eye.pipeline.reloc.template import TemplateRelocalizerFactory

    return TemplateRelocalizerFactory(cfg.reloc)


def create_person_detector(cfg: AppConfig):
    if cfg.arm.detector == "mock":
        from lstk_eye.arm.detect import MockPersonDetector

        return MockPersonDetector()
    try:
        from lstk_eye.arm.detect import YoloPersonDetector
    except ImportError as e:
        raise DependencyError(
            "ultralytics is not installed (needed for arm.detector=yolo)",
            install_hint='pip install "lstk-eye[seg]"',
        ) from e
    return YoloPersonDetector(
        cfg.arm.detector_model, cfg.arm.detector_imgsz, cfg.arm.detector_conf,
        cfg.arm.detector_device, min_keypoints=cfg.arm.detector_min_keypoints,
    )


def create_arm_service(cfg: AppConfig):
    """The arm loop, or None when arm.backend is 'none'. Mock builds a
    simulated arm fed by a MockCamera (tests push frames into it)."""
    backend = cfg.arm.backend
    if backend == "none":
        return None
    from lstk_eye.arm.service import ArmService

    if backend == "mock":
        from lstk_eye.arm.bus import MockArm
        from lstk_eye.arm.camera import MockCamera

        return ArmService(MockArm(), MockCamera(), cfg.arm)
    if backend == "feetech":
        from lstk_eye.arm.bus import FeetechArm
        from lstk_eye.arm.camera import Cv2Camera

        bus = FeetechArm(cfg.arm.port, cfg.arm.calibration_path, cfg.arm.baudrate)
        bus.configure(
            cfg.arm.servo_acceleration, cfg.arm.servo_p, cfg.arm.servo_d,
            cfg.arm.servo_i, (cfg.arm.pan_joint, cfg.arm.tilt_joint),
        )
        camera = Cv2Camera(
            cfg.arm.camera_index, cfg.arm.camera_width, cfg.arm.camera_height, cfg.arm.camera_fps,
            name=cfg.arm.camera_name,
        )
        gyro = None
        if cfg.arm.imu_enabled:
            from lstk_eye.arm.imu import HeadGyro

            gyro = HeadGyro(cfg.arm.imu_port, cfg.arm.imu_yaw_axis, cfg.arm.imu_pitch_axis)
            try:
                gyro.start()
            except OSError as e:  # port busy: run without the fast channel
                import logging

                logging.getLogger(__name__).warning("head gyro disabled: %s", e)
                gyro = None
        return ArmService(bus, camera, cfg.arm, gyro=gyro)
    raise ConfigError(f"unknown arm backend: {backend}")


_GAZE_MATCHER_CACHE: dict = {}


def create_gaze_matcher(cfg: AppConfig):
    """Registration backend for head-aim (see ArmConfig.gaze_matcher). The
    learned matcher (weights on the GPU, warm-up pass) is built once per
    process and reused across activations."""
    kind = cfg.arm.gaze_matcher
    if kind in _GAZE_MATCHER_CACHE:
        return _GAZE_MATCHER_CACHE[kind]
    matcher = _build_gaze_matcher(cfg)
    if kind in ("auto", "lightglue") and type(matcher).__name__ == "LightGlueMatcher":
        _GAZE_MATCHER_CACHE[kind] = matcher
    return matcher


def _build_gaze_matcher(cfg: AppConfig):
    kind = cfg.arm.gaze_matcher
    if kind in ("auto", "lightglue"):
        try:
            from lstk_eye.arm.gaze_lg import LightGlueMatcher

            return LightGlueMatcher()
        except ImportError as e:
            if kind == "lightglue":
                raise DependencyError(
                    "lightglue/torch not installed (needed for arm.gaze_matcher=lightglue)",
                    install_hint='pip install "lstk-eye[arm]" git+https://github.com/cvg/LightGlue.git',
                ) from e
    from lstk_eye.arm.gaze import GazeMatcher

    return GazeMatcher()
