from common import C, RUN, METHODS, read, save

times = {m: read(RUN / "pilot" / m / "done.json")["s_per_step"] for m in METHODS}
capacity = int(C["seconds_per_run"] / max(times.values()))
n = C["steps"] or (3000 if capacity >= 3000 else min(1000, capacity))
if n < 3:
    raise ValueError("Нужно минимум 3 шага. Проверьте скорость и бюджет.")
result = {"steps": n, "pilot_seconds": times, "planned_hours_slowest": max(times.values()) * n / 3600}
print(result)
save(RUN / "budget.json", result)
