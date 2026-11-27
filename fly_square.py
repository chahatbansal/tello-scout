"""Fly a DJI Tello digital twin in a 1 m square in the Cyberwave Playground.

Run:  python fly_square.py
Needs CYBERWAVE_API_KEY in .env (see .env.example).
"""
import os
import time

from dotenv import load_dotenv
from cyberwave import Cyberwave

TELLO_ASSET_ID = "45393ad1-3c4b-4005-813f-281d6d46a417"  # catalog asset "dji/tello"
SIDE_M = 1.0        # length of each side of the square, metres
TURN_RAD = 1.5708   # 90 degrees in radians
PAUSE_S = 2.0       # give the sim time to finish each move

load_dotenv(".env")                      # loads the API key and IDs from .env
cw = Cyberwave(environment_id=os.getenv("CYBERWAVE_ENVIRONMENT_ID"))
cw.affect("playground")                  # free in-browser sim ("simulation" starts a billable MuJoCo instance)

twin_id = os.getenv("TELLO_TWIN_ID")
if twin_id:
    drone = cw.twin(twin_id=twin_id)     # reuse the twin we already made
else:
    # SDK 0.7.5 can't find "dji/tello" by slug once an environment is set,
    # so create it from the asset's ID instead.
    drone = cw.twin(TELLO_ASSET_ID, name="tello-scout")
    print("Created twin. Add these to .env:")
    print(f"  CYBERWAVE_ENVIRONMENT_ID={cw.config.environment_id}")
    print(f"  TELLO_TWIN_ID={drone.uuid}")

try:
    drone.takeoff(altitude=1.0)          # climb to 1 m and hover
    time.sleep(PAUSE_S)
    print("Hovering:", drone.is_hovering())

    for side in range(4):
        print(f"Side {side + 1}/4")
        drone.move_forward(SIDE_M)
        time.sleep(PAUSE_S)
        drone.turn_left(TURN_RAD)
        time.sleep(PAUSE_S)
finally:
    drone.land()                         # always land, even if something above failed
    print("Landed")
    cw.disconnect()
