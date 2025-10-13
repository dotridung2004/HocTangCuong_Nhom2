import numpy as np

ACTIONS = [0, 1, 2, 3]  # UP, DOWN, LEFT, RIGHT
ACTION_TO_VEC = {
    0: (-1, 0),  # UP
    1: (1, 0),   # DOWN
    2: (0, -1),  # LEFT
    3: (0, 1)    # RIGHT
}


def policy_iteration(env, gamma=0.9, theta=1e-4, max_iters=1000):
    """
    Triển khai thuật toán Policy Iteration đúng theo mã giả.
    """

    # 1. Initialization
    states = [tuple(map(int, s)) for s in env.get_all_states()]
    V = {s: 0.0 for s in states}
    policy = {s: np.random.choice(ACTIONS) if not env.is_goal(*s) else None for s in states}

    while True:
        # ===========================
        # 2. Policy Evaluation
        # ===========================
        while True:
            delta = 0.0
            for s in states:
                if env.is_goal(*s):
                    continue

                v = V[s]
                a = policy[s]
                dr, dc = ACTION_TO_VEC[a]
                nr, nc = s[0] + dr, s[1] + dc

                # Xác định trạng thái kế tiếp và phần thưởng
                if not env.in_bounds(nr, nc) or env.is_wall(nr, nc):
                    r = env.wall_reward
                    s_next = s
                else:
                    s_next = (nr, nc)
                    r = env.goal_reward if env.is_goal(nr, nc) else env.step_reward

                V[s] = r + gamma * V.get(s_next, 0.0)
                delta = max(delta, abs(v - V[s]))

            # Điều kiện dừng: Δ < θ
            if delta < theta:
                break

        # ===========================
        # 3. Policy Improvement
        # ===========================
        policy_stable = True

        for s in states:
            if env.is_goal(*s):
                continue

            old_action = policy[s]
            best_a = None
            best_q = -1e9

            for a in ACTIONS:
                dr, dc = ACTION_TO_VEC[a]
                nr, nc = s[0] + dr, s[1] + dc

                if not env.in_bounds(nr, nc) or env.is_wall(nr, nc):
                    r = env.wall_reward
                    s_next = s
                else:
                    s_next = (nr, nc)
                    r = env.goal_reward if env.is_goal(nr, nc) else env.step_reward

                q = r + gamma * V.get(s_next, 0.0)
                if q > best_q:
                    best_q = q
                    best_a = a

            policy[s] = best_a

            if old_action != best_a:
                policy_stable = False

        # Kiểm tra điều kiện dừng toàn bộ thuật toán
        if policy_stable:
            return V, policy
