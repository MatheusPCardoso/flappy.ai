def _build_obs_from_game(self):
    SCREEN_WIDTH = 288
    SCREEN_HEIGHT = 512
    BIRD_X = 50
    MAX_VEL = 10.0
    PIPE_WIDTH = 80
    
    bird_y = self.player.y
    bird_vel = self.player.vel
    
    upcoming = [p for p in self.pipes.upper + self.pipes.lower if p.x + PIPE_WIDTH > BIRD_X]
    if len(upcoming) == 0:
        pipe = (self.pipes.upper + self.pipes.lower)[0]
    else:
        pipe = upcoming[0]

    chosen_upper = None
    chosen_lower = None
    for u, l in zip(self.pipes.upper, self.pipes.lower):
        if u.x + u.w > BIRD_X:
            chosen_upper = u
            chosen_lower = l
            break
    if chosen_upper is None:
        chosen_upper = self.pipes.upper[0]
        chosen_lower = self.pipes.lower[0]

    dist = (chosen_upper.x - BIRD_X) / SCREEN_WIDTH
    dist = np.clip(dist, 0.0, 1.0)

    bird_y_n = bird_y / SCREEN_HEIGHT
    bird_vel_n = np.clip(bird_vel / MAX_VEL, -1.0, 1.0)
    bird_vel_n = (bird_vel_n + 1.0) / 2.0

    pipe_top_n = (chosen_upper.y + chosen_upper.h) / SCREEN_HEIGHT if hasattr(chosen_upper, "h") else max(0.0, (chosen_upper.y / SCREEN_HEIGHT))
    pipe_bottom_n = chosen_lower.y / SCREEN_HEIGHT if hasattr(chosen_lower, "y") else  (chosen_lower.y / SCREEN_HEIGHT)

    obs = np.array([bird_y_n, bird_vel_n, dist, pipe_top_n, pipe_bottom_n], dtype=np.float32)
    return obs
