"""Conservative current-frame alpha repair for the native mirror."""
import cv2
import numpy as np


def refine_garment(bgra, iuv):
    alpha = bgra[:, :, 3]
    solid = cv2.compare(alpha, 128, cv2.CMP_GT)
    x, y, w, h = cv2.boundingRect(solid)
    if not w:
        return np.zeros_like(bgra)
    crop = np.s_[y:y+h, x:x+w]
    mask = solid[crop]
    part = iuv[crop][:, :, 0]
    # Preserve fingers, crossed hands and the face, including internal gaps.
    protect = ((part == 3) | (part == 4) | (part == 23) | (part == 24))
    limit = max(4, int(cv2.countNonZero(mask) * .00035))
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 2:
        small = stats[:, cv2.CC_STAT_AREA] <= limit
        small[0] = False
        mask[small[ids]] = 0
    # Only repair enclosed pinholes. Never bridge a cuff or an open jacket.
    n, ids, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask))
    holes = stats[:, cv2.CC_STAT_AREA] <= limit
    holes[0] = False
    holes[ids[0]] = holes[ids[-1]] = False
    holes[ids[:, 0]] = holes[ids[:, -1]] = False
    holes[ids[protect]] = False
    if holes.any():
        repair = holes[ids].astype(np.uint8)
        colors = bgra[crop][:, :, :3]
        colors[:] = cv2.inpaint(colors, repair, 2, cv2.INPAINT_TELEA)
        mask[repair != 0] = 255
    # Extend interior color across the feathered edge. Predicted background
    # RGB can otherwise create a dark fringe on light-colored sleeves.
    inside = cv2.erode(mask, np.ones((3,3), np.uint8), borderValue=0)
    edge = cv2.subtract(mask, inside)
    colors = bgra[crop][:, :, :3]
    weighted = cv2.blur(cv2.bitwise_and(colors, colors, mask=inside), (3,3))
    weight = cv2.blur(inside, (3,3))
    valid = (edge != 0) & (weight > 0)
    colors[valid] = np.minimum(255, weighted[valid].astype(np.float32)*255 / weight[valid,None])
    alpha[:] = cv2.GaussianBlur(solid, (3, 3), .7)
    alpha[solid == 0] = 0
    alpha[crop][protect] = 0
    return bgra
