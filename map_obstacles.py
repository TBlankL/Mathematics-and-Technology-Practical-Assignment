# 生成 12 个障碍（shapely 对象），并对每个做 buffer(10)
# 假设地图尺寸 800x800，坐标系与题目一致。
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
import matplotlib.pyplot as plt

def make_obstacles(buffer_dist=10.0):
    obs = []

    # 1. 正方形 左下 (300,400), 边长 200
    x,y = 300.0, 400.0
    side = 200.0
    square1 = box(x, y, x+side, y+side)   # box(minx, miny, maxx, maxy)
    obs.append(square1.buffer(buffer_dist))

    # 2. 圆心 (550,450), 半径 70
    circle2 = Point(550.0, 450.0).buffer(70.0)
    obs.append(circle2.buffer(buffer_dist))  # double buffer ok (effectively radius + 10)

    # 3. 平行四边形：底左 (360,240), 底边长 140, 左上顶点 (400,330)
    bl = (360.0, 240.0)   # bottom-left
    br = (bl[0] + 140.0, bl[1])  # bottom-right
    tl = (400.0, 330.0)   # given top-left
    # left side vector = tl - bl
    vx = tl[0] - bl[0]
    vy = tl[1] - bl[1]
    tr = (br[0] + vx, br[1] + vy)
    parallelogram3 = Polygon([bl, br, tr, tl])
    obs.append(parallelogram3.buffer(buffer_dist))

    # 4. 三角形：给三个顶点 (280,100), (345,210), (410,100)
    tri4 = Polygon([(280.0,100.0),(345.0,210.0),(410.0,100.0)])
    obs.append(tri4.buffer(buffer_dist))

    # 5. 正方形 左下 (80,60), 边长 150
    x5,y5 = 80.0, 60.0
    s5 = 150.0
    square5 = box(x5,y5,x5+s5,y5+s5)
    obs.append(square5.buffer(buffer_dist))

    # 6. 三角形 顶点 (60,300), (150,435), (235,300)
    tri6 = Polygon([(60.0,300.0),(150.0,435.0),(235.0,300.0)])
    obs.append(tri6.buffer(buffer_dist))

    # 7. 长方形 左下 (0,470), 长 220, 宽 60  (我理解长为 x 方向)
    x7,y7 = 0.0, 470.0
    L7, W7 = 220.0, 60.0
    rect7 = box(x7, y7, x7+L7, y7+W7)
    obs.append(rect7.buffer(buffer_dist))

    # 8. 平行四边形 左下 (150,600), 底边长 90, 左上顶点 (180,680)
    bl8 = (150.0, 600.0)
    br8 = (bl8[0] + 90.0, bl8[1])
    tl8 = (180.0, 680.0)
    vx8 = tl8[0] - bl8[0]; vy8 = tl8[1] - bl8[1]
    tr8 = (br8[0] + vx8, br8[1] + vy8)
    paralle8 = Polygon([bl8, br8, tr8, tl8])
    obs.append(paralle8.buffer(buffer_dist))

    # 9. 长方形 左下 (370,680), 长 60, 宽 120
    x9,y9 = 370.0, 680.0
    L9,W9 = 60.0, 120.0
    rect9 = box(x9,y9,x9+L9,y9+W9)
    obs.append(rect9.buffer(buffer_dist))

    # 10. 正方形 左下 (540,600), 边长 130
    x10,y10 = 540.0, 600.0
    s10 = 130.0
    square10 = box(x10,y10,x10+s10,y10+s10)
    obs.append(square10.buffer(buffer_dist))

    # 11. 正方形 左下 (640,520), 边长 80
    x11,y11 = 640.0, 520.0
    s11 = 80.0
    square11 = box(x11,y11,x11+s11,y11+s11)
    obs.append(square11.buffer(buffer_dist))

    # 12. 长方形 左下 (500,140), 长 300, 宽 60
    x12,y12 = 500.0, 140.0
    L12,W12 = 300.0, 60.0
    rect12 = box(x12,y12,x12+L12,y12+W12)
    obs.append(rect12.buffer(buffer_dist))

    return obs

# 使用示例并可视化检查
if __name__ == "__main__":
    obstacles = make_obstacles(buffer_dist=10.0)
    # 可选：合并显示（不合并也可）
    union = unary_union(obstacles)
    fig, ax = plt.subplots(figsize=(6,6))

    # 绘制每个障碍
    for p in obstacles:
        xs, ys = p.exterior.xy
        ax.fill(xs, ys, alpha=0.6)
    ax.set_xlim(-10,810); ax.set_ylim(-10,810)
    ax.set_aspect('equal')
    ax.set_title("Buffered obstacles (buffer=10)")
    plt.show()
