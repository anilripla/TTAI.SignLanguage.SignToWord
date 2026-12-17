import sys
from pathlib import Path

# Automatically finds the Test Project root (where the .pyproj file lives),
# falling back to .parents[1] if the test file is one subfolder deep.
def get_test_project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if any(parent.glob("*.pyproj")):
            return parent
    return current.parents[1]

TEST_PROJECT_ROOT = get_test_project_root()
SOLUTION_ROOT = TEST_PROJECT_ROOT.parent

# Replace "MainProject" with your actual main project folder name if needed
MAIN_PROJECT_DIR = SOLUTION_ROOT / "TTAI.SignLanguage.SignToWord"
if MAIN_PROJECT_DIR.exists() and str(MAIN_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_PROJECT_DIR))

from configuration.config import SLConfig
from extractor.landmark_extractor import LandmarkExtractor
from extractor.landmark_visualizer import check_handedness_consistency, render_verification_video

def test_landmark_visualizer() -> None:
    """Test entry point discovered by Visual Studio Test Explorer."""
    cfg = SLConfig()

    videos = sorted(cfg.VIDEO_DIR.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found in {cfg.VIDEO_DIR}")
    test_video = videos[0]

    # Output to <TestProject>/artifacts/
    artifacts_dir = TEST_PROJECT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_video = artifacts_dir / f"landmark_visualizer_{test_video.stem}.mp4"

    print(f"Testing video: {test_video}")
    extractor = LandmarkExtractor(cfg)
    seq = extractor.extract_from_video(test_video)

    assert seq.shape[0] > 0, "Extractor returned 0 frames"
    assert seq.shape[1:] == (49, 3), f"Expected (T, 49, 3), got {seq.shape}"

    alignment = check_handedness_consistency(seq)
    assert alignment["left_aligned"], "Left hand landmarks appear swapped with right wrist!"
    assert alignment["right_aligned"], "Right hand landmarks appear swapped with left wrist!"

    saved_path = render_verification_video(test_video, seq, out_video)
    assert saved_path.exists() and saved_path.stat().st_size > 0, f"Output video was not created at {saved_path}"


if __name__ == "__main__":
    test_landmark_visualizer()
