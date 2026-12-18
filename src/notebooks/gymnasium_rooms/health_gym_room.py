import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class HealthCareRoom(gym.Env):
    """
    Aloca turnos usando até 50 profissionais por cargo em cada episódio.
    """

    def __init__(self, staff, shifts, max_candidates=50):
        super().__init__()
        
        self.staff = staff.reset_index(drop=True).copy()
        self.shifts = shifts.reset_index(drop=True).copy()
        
        self.shifts["Start"] = pd.to_datetime(self.shifts["Start"], format="mixed", errors="coerce")
        self.shifts["End"] = pd.to_datetime(self.shifts["End"], format="mixed", errors="coerce")

        self.n_shifts = len(self.shifts)
        self.max_candidates = int(max_candidates)

        # Ações: posição 0..49 na lista do cargo atual; 50 = deixar vago. (50 ações distintas do cargo atual)
        self.action_space = spaces.Discrete(self.max_candidates + 1)

        # Progresso + horas dos 50 candidatos possíveis no turno atual.
        self.observation_space = spaces.Box(
            low=0, high=1, 
            shape=(self.max_candidates + 1,), 
            dtype=np.float32
        )

        self.reset()


    def reset(self, *, seed=None, options=None):
        """ Reiniciar o Ambiente do zero """

        super().reset(seed=seed)

        self.current_shift = 0
        self.hours_per_month = np.zeros(len(self.staff), dtype=np.float32)
        self.end_last_shift = [None] * len(self.staff)
        self.scale = []
        self.masked = np.zeros(self.max_candidates + 1, dtype="int")

        # Sorteia uma amostra fixa de até 50 profissionais para cada cargo
        # presente nos turnos deste episódio.
        self.staff_by_role = {}
        roles = self.shifts["Agent Req"].dropna().astype(str).unique()

        for role in roles:
            eligible = [
                i for i, value in enumerate(self.staff["skills"])
                if self.has_skills(value, role)
            ]

            if len(eligible) > self.max_candidates:
                eligible = self.np_random.choice(
                    eligible, size=self.max_candidates, replace=False
                ).tolist()
                
            self.staff_by_role[role] = eligible

        return self._observation(), {}


    @staticmethod
    def has_skills(value, requirement):
        """ 
        Avaliação se o Funcionário possui pelo menos um
        dos cargos requisitados pelo turno
        """
        skills =[x.strip().replace("'","") for x in str(value).lower().replace("{","").replace("}","").strip().split(",")]

        return requirement.lower().strip() in [skill for skill in skills]


    def _current_candidates(self):
        """ 
        Retorna o grupo de candidatos por papel esperado no turno 
        """
        if self.current_shift >= self.n_shifts:
            return []
        role = str(self.shifts.iloc[self.current_shift]["Agent Req"])
        return self.staff_by_role.get(role, [])


    def _observation(self):
        values = np.zeros(self.max_candidates + 1, dtype=np.float32)
        values[0] = self.current_shift / max(self.n_shifts, 1)
        for slot, staff_index in enumerate(self._current_candidates(), start=1):
            capacity = max(float(self.staff.iloc[staff_index]["capacity_per_month"]), 1)
            values[slot] = np.clip(self.hours_per_month[staff_index] / capacity, 0, 1)
        return values


    def greedy_action(obs, env):
        """Escolhe o candidato elegível com menos horas relativas já usadas.
        """
        candidates = env._current_candidates()
        if not candidates:
            return env.max_candidates   # skip
        
        ratios = obs[1:1 + len(candidates)]
        
        return env.max_candidates if ratios.max() == 0 else int(ratios.argmin()) # Avalia se possui algum candidato viável


    def step(self, action):
        
        if self.current_shift >= self.n_shifts:
            raise RuntimeError("Episódio encerrado; chame reset() antes de step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Ação inválida: {action}")

        shift_index = self.current_shift
        main_shift = self.shifts.iloc[shift_index]
        candidates = self._current_candidates()
        reward, info = -0.01, {}

        if action == self.max_candidates or action >= len(candidates):
            reward -= 1.0
            info["resultado"] = "turno descoberto"
        else:
            staff_index = candidates[int(action)]
            professional = self.staff.iloc[staff_index]

            duration = (main_shift["End"] - main_shift["Start"]).total_seconds() / 3600

            rest_ok = (
                self.end_last_shift[staff_index] is None
                or (main_shift["Start"] - self.end_last_shift[staff_index]).total_seconds() >= 11 * 3600
            )
            capacity_ok = (
                self.hours_per_month[staff_index] + duration
                <= float(professional["capacity_per_month"])
            )

            if rest_ok and capacity_ok:
                self.hours_per_month[staff_index] += duration
                self.end_last_shift[staff_index] = main_shift["End"]
                self.scale.append((shift_index, staff_index))
                reward += 1.0
                info["resultado"] = "alocado"
            else:
                reward -= 1.0
                info.update(resultado="alocação inválida", descanso_ok=rest_ok, capacidade_ok=capacity_ok)

        self.current_shift += 1
        terminated = self.current_shift == self.n_shifts
        if terminated:
            info["escala"] = self.scale.copy()
        return self._observation(), reward, terminated, False, info


    def render(self):
        """ 
        Impressão dos turnos
        """