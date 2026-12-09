"""Confirmed shutdown for the supported-robot arm smoke test only.

Calling this function sends commands. Passive requires load-bearing support.
It deliberately leaves connection ownership to the caller.
"""
import time


def confirmed_exit(client, mode='passive', timeout=5., max_age=.1):
    if mode not in ('passive', 'pd_stand') or timeout <= 0 or max_age <= 0:
        raise ValueError('Invalid smoke exit configuration')
    end = time.monotonic() + timeout
    next_send = 0.
    requested = False
    while time.monotonic() < end:
        now = time.monotonic()
        if now >= next_send:
            client.send_stream(False)
            client.send_mode(mode)
            requested = True
            next_send = now + .5
        state = client.latest_state
        age = client.last_state_age_s
        if (requested and client.connected and state is not None
                and age is not None and 0 <= age <= max_age
                and state.stream is False and state.mode == mode):
            return dict(confirmed=True, mode=state.mode, stream=state.stream,
                        enable=state.enable, age_s=age)
        time.sleep(.02)
    raise TimeoutError('Smoke exit was sent but actual mode/stream not confirmed')
