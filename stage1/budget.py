from common import C, RUN, read, save

times = {"kd": read(RUN / "pilot/kd/done.json")["s_per_step"]}
capacity = int(C["seconds_per_run"] / max(times.values()))
n = C["steps"] or (3000 if capacity >= 3000 else min(1000, capacity))
if n < 3:
    raise ValueError("Нужно минимум 3 шага. Проверьте скорость и бюджет.")
result = {"steps": n, "pilot_seconds": times, "estimated_kd_hours": times["kd"] * n / 3600}
print(result)
save(RUN / "budget.json", result)
