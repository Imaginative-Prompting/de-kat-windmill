"""A crop of one 4K frame with a labelled pixel grid, for reading pick coordinates. usage:
picksheet.py <frame> <x0,y0,x1,y1> <out.jpg> [grid=50] [width=1600] [label:u,v ...]  (u,v drawn as cyan crosses)"""
import sys
import cv2
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import cams as C
n, box, out = int(sys.argv[1]), [int(v) for v in sys.argv[2].split(",")], sys.argv[3]
g = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 50
W = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5].isdigit() else 1600
marks = [a for a in sys.argv[4:] if ":" in a]
im = cv2.imread(str(C.MAIN / f"local/entry-r13/f4k/f{n:06d}.jpg"))
x0, y0, x1, y1 = box
cr = im[y0:y1, x0:x1].copy()
s = W / (x1 - x0)
cr = cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
for x in range((x0 // g + 1) * g, x1, g):
    X = int((x - x0) * s); major = x % (g * 2) == 0
    cv2.line(cr, (X, 0), (X, cr.shape[0]), (0, 255, 255) if major else (0, 160, 160), 1)
    if major: cv2.putText(cr, str(x), (X + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
for y in range((y0 // g + 1) * g, y1, g):
    Y = int((y - y0) * s); major = y % (g * 2) == 0
    cv2.line(cr, (0, Y), (cr.shape[1], Y), (0, 255, 255) if major else (0, 160, 160), 1)
    if major: cv2.putText(cr, str(y), (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
for m in marks:
    lab, _, uv = m.partition(":"); u, v = [float(t) for t in uv.split(",")]
    X, Y = int((u - x0) * s), int((v - y0) * s)
    cv2.drawMarker(cr, (X, Y), (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
    cv2.putText(cr, lab, (X + 6, Y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
cv2.putText(cr, f"f{n}", (cr.shape[1] - 80, cr.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.imwrite(out, cr, [cv2.IMWRITE_JPEG_QUALITY, 90])
