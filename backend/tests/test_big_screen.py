import numpy as np
import cv2

from app.ai.pipeline.screen_check import looks_like_big_screen


def phone_close_up():
    frame = np.full((480, 640, 3), 15, np.uint8)  # dark bezel / background
    frame[120:400, 150:520] = (200, 210, 220)  # bright screen content
    cv2.circle(frame, (300, 300), 25, (0, 90, 255), -1)  # the "fire"
    return frame


def test_close_up_phone_is_recognised():
    assert looks_like_big_screen(phone_close_up(), [275, 275, 325, 325])


def test_fire_outside_the_screen_is_not():
    assert not looks_like_big_screen(phone_close_up(), [20, 20, 60, 60])


def test_plain_bright_room_is_not_a_screen():
    room = np.full((480, 640, 3), 170, np.uint8)
    cv2.circle(room, (300, 300), 25, (0, 90, 255), -1)
    assert not looks_like_big_screen(room, [275, 275, 325, 325])


def test_small_bright_rectangle_is_ignored():
    frame = np.full((480, 640, 3), 15, np.uint8)
    frame[200:260, 280:340] = (200, 210, 220)  # under 12% of the frame
    assert not looks_like_big_screen(frame, [295, 215, 325, 245])
