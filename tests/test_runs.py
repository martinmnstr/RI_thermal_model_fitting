from rcfit import runs


def test_make_run_dir_stores_config(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path)
    run_dir = runs.make_run_dir({"name": "t", "seed": 0})
    assert runs.load_config(run_dir / "config.yaml") == {"name": "t", "seed": 0}


def test_safe_workers_respects_user_thread_limit(monkeypatch):
    assert runs.user_threads() >= 1  # this process counts itself
    monkeypatch.setattr(runs, "free_tasks", lambda: None)
    monkeypatch.setattr(runs, "cpu_quota", lambda: None)
    monkeypatch.setattr(runs, "user_threads", lambda: 400)
    monkeypatch.setattr(runs.resource, "getrlimit", lambda _: (512, 1024))
    assert runs.safe_workers(60, per_worker=6, reserve=40) == 12  # (512-400-40)//6
