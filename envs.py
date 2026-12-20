import gymnasium as gym
import ale_py

from wrappers import FrameSkip, ResizeObservation, FrameStack, ClipReward


# the one place the env + wrapper chain is built, for training and playback.
#
# frameskip=1 matters: ALE/DonkeyKong-v5 skips 4 frames internally by default,
# so on top of our own FrameSkip the agent would only act every 16 frames and
# the flicker max-pool would compare frames 4 apart instead of consecutive ones.
# Disabling ALE's skip makes FrameSkip the single source of frame skipping.
def make_env(cfg, render_mode=None):
    gym.register_envs(ale_py)
    env = gym.make(
        "ALE/DonkeyKong-v5",
        obs_type="grayscale",
        frameskip=1,
        repeat_action_probability=cfg.sticky_action_prob,
        render_mode=render_mode,
    )
    env = FrameSkip(env, skip=cfg.frame_skip)
    env = ClipReward(env)
    env = ResizeObservation(env, size=(84, 84))
    env = FrameStack(env, num_frames=cfg.num_frames)
    return env
