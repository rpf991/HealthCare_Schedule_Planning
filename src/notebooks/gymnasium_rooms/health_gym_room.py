import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

class HealthCareRoom(gym.Env):
    """
    Ambiente de Adaptação de turnos hospitalares:

    - staff: Dataframe de profissionais
    - shift: Dataframe de turnos
    - max_candidates: máximo de candidatos considerados por turno
    """

    def __init__(self, staff, shifts, max_candidates=50):
        super().__init__()
        
        self.staff = staff.reset_index(drop=True).copy()
        self.shifts = shifts.reset_index(drop=True).copy()
        self.shifts["Start"] = pd.to_datetime(self.shifts["Start"], format="mixed", errors="coerce")
        self.shifts["End"] = pd.to_datetime(self.shifts["End"], format="mixed", errors="coerce")

        # Remoção de turnos com data inválida
        invalid_dates = self.shifts["Start"].isna() | self.shifts["End"].isna()

        if invalid_dates.any():
            print(f"![Alerta]: removendo {int(invalid_dates.sum())} turnos com datas inválidas")

        # Filtrar os casos de datas válidas e ordená-los pela data de início
        self.shifts = self.shifts.iloc[~invalid_dates].sort_values("Start").reset_index(drop=True)

        self.n_shifts = len(self.shifts)
        self.max_candidates = int(max_candidates)

        # Ações: posição 0..49 na lista do cargo atual; 50 = deixar vago. (50 ações distintas do cargo atual)
        self.action_space = spaces.Discrete(self.max_candidates + 1)

        # Progresso + horas dos 50 candidatos possíveis no turno atual.
        self.observation_space = spaces.Box(low=0,high=1,shape=(self.max_candidates + 1),dtype=np.float32)

        # Reiniciar o ambiente do zero
        self.reset()


    # =============== Helpers ===============

    @staticmethod
    def has_skills(value, requirement):
        """ 
        Avaliação se o Funcionário possui pelo menos um dos cargos requisitados para o turno
        """
        raw = str(value).replace("{","").replace("}","").strip()
        return requirement.lower().strip() in [x.strip().replace("'","") for x in raw.split(",")]


    def _current_candidates(self):
        """ 
        Retorna o grupo de candidatos por papel esperado no turno 
        """
        if self.current_shift >= self.n_shifts:
            return []
        
        role = str(self.shifts.iloc[self.current_shift]["Agent Req"]).strip().lower()
        return self.staff_by_role.get(role, [])


    def _duration(self, current_shift):
        """ 
        Calculo da Duração do Turno 
        """
        return (current_shift["End"] - current_shift["Start"]).total_seconds() / 3600


    def _check_allocation(self, staff_index, shift):
        """ 
        Checa se é possível realizar a alocação de um profissional a um turno
        """
        professional = self.staff[staff_index]
        duration = self._duration(current_shift=shift)
        start, end = shift["Start"], shift["End"]

        # 1) Checagem de Sobreposição + Descanso 11h
        for (s, e) in self.allocated_intervals[staff_index]:

            if not (end <= s or e <= start):
                return False, "sobreposição"
            
            gap = (s-end).total_seconds()/3600 if end <= s else (start-e).total_seconds()/3600
            if gap < 11: # Avaliação se o descanso não está acima de 11 h
                return False, f"descanso ({gap:.1f} h)"

        # 2) Capacidade mensal
        if self.hours_per_month + duration > (professional["capacity_per_month"]):
            return False, "mensal_capacity"

        # 3) Capacidade semanal
        week = shift["Start"].isocalendar()[:2] 
        if self.hours_per_week[staff_index].get(week, 0.0) + duration > 40:
            return False, "semanal_capacity"

        # 4) Avaliação em Dias Consecutivos (se os dias conse)
        worked_days = {s.date() for (s,e) in self.allocated_intervals[staff_index]}
        worked_days.add(start.date())

        consecutive_days = 1
        date_diff = start.date() - pd.Timedelta(days=1)

        while date_diff in worked_days:
            consecutive_days += 1
            date_diff -= pd.Timedelta(days=1)

            if consecutive_days > 6:
                return False, "dias_consecutivos"

        return True, "ok"


    def _build_action_mask(self):
        """
        Vetor booleano calculado para cada step, e então avaliando se a ação é possivel
        """
        mask = np.zeros(self.max_candidates + 1, dtype=bool)
        mask[self.max_candidates] = True  

        if self.current_shift < self.n_shifts:
            shift = self.shifts.loc[self.current_shift]

            for (i,staff_index) in enumerate(self._current_candidates()):

                if i >= self.max_candidates:
                    break

                ok, _ = self._check_allocation(staff_index=staff_index, shift=shift)
                mask[i] = ok 

        return mask



    # =============== Gymnasium API ===============

    def reset(self, *, seed=None, options=None):
        """ Reiniciar o Ambiente do zero """
        super().reset(seed=seed)

        # Reiniciar os estados
        self.current_shift = 0
        self.hours_per_month = np.zeros(len(self.staff), dtype=np.float32)
        self.hours_per_week = [dict() for _ in range(len(self.staff))]
        self.allocated_intervals = [[] for _ in range(len(self.staff))]
        self.scale = []

        # Sorteia uma amostra fixa de até 50 profissionais para cada cargo
        # presente nos turnos deste episódio.
        self.staff_by_role = {}
        roles = self.shifts["Agent Req"].dropna().astype(str).str.strip().str.lower().unique()

        for role in roles:
            eligible = [i for i, value in enumerate(self.staff["skills"]) if self.has_skills(value, role)]

            if len(eligible) > self.max_candidates:
                eligible = self.np_random.choice(eligible, size=self.max_candidates, replace=False).tolist()
                
            self.staff_by_role[role] = eligible

        return self._observation(), {}


    def _observation(self):
        obs = np.zeros(self.max_candidates + 1, dtype=np.float32)
        obs[0] = self.current_shift / max(self.n_shifts, 1)

        for slot, staff_index in enumerate(self._current_candidates(), start=1):
            if slot >= staff_index:
                break

            capacity = max(float(self.staff.iloc[staff_index]["capacity_per_month"]), 1)
            obs[slot + 1] = np.clip(self.hours_per_month[staff_index] / capacity, 0, 1)
        return obs
    

    def step(self, action):
        if self.current_shift >= self.n_shifts:
            raise RuntimeError("Episódio encerrado; chame reset() antes de step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Ação inválida: {action}")

        main_shift = self.shifts.iloc[self.current_shift]
        candidates = self._current_candidates()
        action_mask = self._build_action_mask()

        duration = self._duration()
        reward, info, staff_index, reason = -0.01, {}, None, ""

        if action == self.max_candidates:
            reward -= 1.0
            info["resultado"] = "skip"
            reason = "skip"

        if not action_mask[action]:
            reward -= 1.0
            info["resultado"] = "ilegal"
            reason = "ilegal"

        if action >= len(candidates):
            reward -= 1.0 
            info["resultado"] = "fora_lista"
            reason = "fora_lista"
        else:
            staff_index = candidates[action]
            can_allocate, why = self._check_allocation(staff_index=staff_index, shift=main_shift)

            if can_allocate:
                # Acúmulo das horas por mês
                self.hours_per_month[staff_index] += duration

                # Acúmulo das horas por semana
                week = main_shift["Start"].isocalendar()[:2]
                self.hours_per_week[staff_index][week] = (self.hours_per_week[staff_index].get(week, 0.0) + duration)

                self.allocated_intervals[staff_index].append((main_shift["Start"],main_shift["End"]))
                self.scale.append((self.current_shift, staff_index))

                reward += 1.0
                info["resultado"] = "alocado"
                reason = "ok"
            else:
                reward -= 1.0 
                info["resultado"] = f"bloqueado: {why}"
                reason = why

        self.current_shift += 1
        terminated = self.current_shift >= self.n_shifts
        if terminated:
            info["escala"] = self.scale.copy()
        
        return self._observation(), reward, terminated, False, info








    @staticmethod 
    def greedy_action(obs, env):
        """
        Escolhe o candidato elegível com menos horas relativas já usadas.
        """
        candidates = env._current_candidates()
        if not candidates:
            return env.max_candidates   # skip
        
        ratios = obs[1:1 + len(candidates)]
        
        return env.max_candidates if ratios.max() == 0 else int(ratios.argmin()) # Avalia se possui algum candidato viável


    def print_current_action(self, action, staff_index, cap, rest, info, reward, main_shift, duration):
        """ 
        Impressão dos turnos
        """
        current_candidates = len([x for x in self.masked if x != 1])
        current_facility = main_shift['Facility ID']
        start_date = main_shift["Start"]
        end_date = main_shift["End"]
        professional_id = (
            self.staff.iloc[staff_index]["Staff ID"]
            if staff_index is not None
            else "—"
        )

        print(f"[{self.current_shift}/{self.n_shifts}] | Fac {current_facility} | {start_date} -> {end_date} ({duration} h) | {current_candidates} candidatos")

        print(f"ação = {action} ({professional_id}) | teve_descando={rest} | possui_capacidade={cap} | recompensa={reward} | status_atual = {info.get('resultado', '')}")


    def step(self, action):
        
        if self.current_shift >= self.n_shifts:
            raise RuntimeError("Episódio encerrado; chame reset() antes de step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Ação inválida: {action}")

        shift_index = self.current_shift
        main_shift = self.shifts.iloc[shift_index]
        candidates = self._current_candidates()
        reward, info = -0.01, {}
        staff_index = None
        duration = self._duration(current_shift=main_shift)
        rest_ok = capacity_ok = None

        if action == self.max_candidates or action >= len(candidates):
            reward -= 1.0
            info["resultado"] = "turno descoberto"
        else:
            staff_index = candidates[int(action)]
            professional = self.staff.iloc[staff_index]

            rest_ok = (
                self.end_last_shift[staff_index] is None
                or (main_shift["Start"] - self.end_last_shift[staff_index]).total_seconds() >= 11 * 3600
            )
            capacity_ok = (
                self.hours_per_month[staff_index] + duration
                <= float(professional["capacity_per_month"])
            )

            if rest_ok and capacity_ok and self.masked[int(action)] == 0:
                self.hours_per_month[staff_index] += duration
                self.end_last_shift[staff_index] = main_shift["End"]
                self.scale.append((shift_index, staff_index))
                reward += 1.0
                self.masked[int(action)] = 1
                info["resultado"] = "alocado"
            else:
                reward -= 1.0
                info.update(resultado="alocação inválida", descanso_ok=rest_ok, capacidade_ok=capacity_ok)

        self.print_current_action(
            action, staff_index, capacity_ok, rest_ok, info, reward, main_shift, duration
        )

        self.current_shift += 1
        terminated = self.current_shift == self.n_shifts
        if terminated:
            info["escala"] = self.scale.copy()
        return self._observation(), reward, terminated, False, info
