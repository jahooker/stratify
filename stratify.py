#!/lmb/home/jhooker/anaconda3/bin/python
import os
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import mrcfile
import starfile

cmap = plt.get_cmap('viridis')  # Colormap for FIB damage

LMB = mpl.backend_bases.MouseButton(1)
RMB = mpl.backend_bases.MouseButton(3)

tomogram_filename = sys.argv[1]
data_fn = sys.argv[2] if len(sys.argv) >= 3 else None

def fix_particles(df):
    def f(imagename):
        parts = imagename.split('/')
        return parts[parts.index('subtomo') + 1]
    df['rlnMicrographName'] = df['rlnImageName'].apply(f)

def normalised(v: np.ndarray) -> np.ndarray:
    return v / np.sqrt(np.sum(v ** 2))

def lamella(tomogram_filename, data_fn):
    tn, ext = os.path.splitext(os.path.basename(tomogram_filename))
    tomogram = mrcfile.read(tomogram_filename)
    data = data_fn and starfile.read(data_fn)
    particles = data and data['particles']
    if particles is not None:
        if 'rlnMicrographName' not in particles:
            fix_particles(particles)
        these = particles['rlnMicrographName'] == tn
        particles = particles[these]
    w, h, d = tomogram.shape
    with mrcfile.open(tomogram_filename) as mrc:
        cella = mrc.header.cella
        x, y, z = np.round(  np.array((cella.x, cella.y, cella.z))
                           / np.array((d, h, w)), decimals=3)
        assert x == y == z, "Tomogram pixel spacing is different in X,Y,Z!"
        tomogram_angpix = x
    scale = 1 if data is None else \
        float(data['optics']['rlnImagePixelSize'] / tomogram_angpix)
    i = d // 2 // 10 * 10
    fig, ax = plt.subplots(figsize=(8, 8 * w / h))
    artist = ax.imshow(tomogram[:,:,i], cmap='gray')
    overlay = ax.imshow(np.zeros((w, h)), cmap=cmap, alpha=0, vmin=0, vmax=1)
    uline, = ax.plot([], [], marker='^', linestyle='', color=cmap(1.))
    dline, = ax.plot([], [], marker='v', linestyle='', color=cmap(1.))
    uplane_line, = ax.plot([], [], linestyle='-', color=cmap(1.))
    dplane_line, = ax.plot([], [], linestyle='-', color=cmap(1.))
    scatter = ax.scatter([], [], marker='o', color='orange', linewidths=0)
    uplane = None
    dplane = None

    upoints = {}
    dpoints = {}

    def default_model():
        uplane = np.array([0, 1, 0]), np.array([[h/2,   w/3, d/2]])
        dplane = np.array([0, 1, 0]), np.array([[h/2, 2*w/3, d/2]])
        return uplane, dplane

    def setuline():
        xy = upoints[i] if i in upoints else []
        uline.set_data([x for x, y in xy], [y for x, y in xy])

    def setdline():
        xy = dpoints[i] if i in dpoints else []
        dline.set_data([x for x, y in xy], [y for x, y in xy])

    def draw_particles(particles, *, DEBUG=False):
        if particles is None: return

        # Position scatter points
        if not DEBUG:
            # Show all particles within 5 pixels of this slice
            these = np.abs(particles['rlnCoordinateX'] * scale - i) <= 5
            these_particles = particles[these]
            N = len(these_particles)
            print(f'{N} particles within 5 pixels of slice {i}')
            xyz = np.array((these_particles['rlnCoordinateX'],
                            these_particles['rlnCoordinateY'],
                            these_particles['rlnCoordinateZ'])) * scale
            assert xyz.shape == (3, N)
            scatter.set_offsets(xyz[[1,2],:].T)
        else:
            step = 25
            y = np.arange(0, h + 1, step)
            z = np.arange(0, w + 1, step)
            yz = np.array(np.meshgrid(y, z)).T
            x = np.full((len(y), len(z), 1), i)
            xyz = np.dstack((x, yz)).T.reshape(3, -1)
            assert xyz.shape == (3, x.size)
            scatter.set_alpha(0.5)
            scatter.set_offsets(xyz[[1,2],:].T)
            # scatter.set_color(cmap(xyz[1] / h))  # Colour by y
            # scatter.set_color(cmap(xyz[2] / w))  # Colour by z

        nonlocal uplane, dplane
        if uplane is None and dplane is None:
            uplane, dplane = default_model()
        if uplane is not None and dplane is not None:
            # Colour scatter points
            un, (uc,) = uplane
            dn, (dc,) = dplane
            reorder = [2,0,1]
            un, uc, dn, dc = un[reorder], uc[reorder], dn[reorder], dc[reorder]
            n = normalised(un + dn)  # Combine top and bottom normals

            # Color particles
            du = np.dot(n, xyz) - np.dot(n, uc)
            dd = np.dot(n, dc) - np.dot(n, xyz)
            thick = np.abs(np.dot(n, dc) - np.dot(n, uc))
            print(f'Lamella thickness: {int(thick)} px'
                  f' = {int(thick * tomogram_angpix / 10)} nm')
            damage = np.minimum(du, dd) * tomogram_angpix / 10 / 50
            scatter.set_color(cmap(1 - damage))

            # Color overlay
            yz = np.array(np.meshgrid(np.arange(h), np.arange(w))).T
            x = np.full((h, w, 1), i)
            xyz = np.dstack((x, yz))
            xyzn = np.dot(xyz, n.reshape(3))
            du = xyzn - np.dot(n, uc)
            dd = np.dot(n, dc) - xyzn
            damage = np.minimum(du, dd) * tomogram_angpix / 10 / 50
            overlay.set_alpha(0.2)
            overlay.set_data(1 - damage.T)

    def onclick(event):
        p = event.xdata, event.ydata
        if event.button == LMB:
            if i in upoints:
                upoints[i].append(p)
            else:
                upoints[i] = [p]
            setuline()
        if event.button == RMB:
            if i in dpoints:
                dpoints[i].append(p)
            else:
                dpoints[i] = [p]
            setdline()

    def changeslice(newi):
        nonlocal i, uplane, dplane
        if not (0 <= newi < tomogram.shape[-1]): return
        i = newi
        artist.set_data(tomogram[:,:,i])
        vc = determine_lamella_tilt(upoints)
        draw_plane_intersection(vc, uplane_line)
        uplane = vc
        vc = determine_lamella_tilt(dpoints)
        draw_plane_intersection(vc, dplane_line)
        dplane = vc
        print(f'Slice {i}/{tomogram.shape[-1]}')

    def flatten_model():
        if uplane is not None and dplane is not None:
            pass

    def onkeydown(event):
        nonlocal i
        if event.key == 'up':
            changeslice(i + 10)
        if event.key == 'down':
            changeslice(i - 10)
        if event.key == 'f':
            flatten_model()
        setuline()
        setdline()
        draw_particles(particles)
        if event.key == 'u':  # Update model
            vc = determine_lamella_tilt(upoints)
            draw_plane_intersection(vc, uplane_line)
            if vc is not None:
                v, c = vc
                costheta = np.dot(v, np.array((0, 1, 0)))
                theta = np.arccos(np.abs(costheta))
                print(f'Top surface of lamella is tilted by {np.degrees(theta):.1f}°')
            vc = determine_lamella_tilt(dpoints)
            draw_plane_intersection(vc, dplane_line)
            if vc is not None:
                v, c = vc
                costheta = np.dot(v, np.array((0, 1, 0)))
                theta = np.arccos(np.abs(costheta))
                print(f'Bottom surface of lamella is tilted by {np.degrees(theta):.1f}°')

    def draw_plane_intersection(vc, artist):
        # https://en.wikipedia.org/wiki/Plane–plane_intersection
        nonlocal i
        if vc is None: return
        v, c = vc
        u = np.array((0, 0, 1))
        uxv = np.cross(u, v)
        h1 = i
        h2 = np.dot(v, c.T)
        uv = np.dot(u, v)
        c1 = (h1 - h2 * uv) / (1 - uv ** 2)
        c2 = (h2 - h1 * uv) / (1 - uv ** 2)
        l = np.linspace(-1000, +1000, 2).reshape(-1, 1)
        r = c1 * u + c2 * v + l * uxv
        artist.set_data(r[:,0], r[:,1])

    cids = [
        fig.canvas.mpl_connect('button_press_event', onclick),
        fig.canvas.mpl_connect('key_press_event', onkeydown),
    ]

    def determine_lamella_tilt(points: dict):
        xyz = []
        for z, points2d in points.items():
            xyz.extend((x, y, z) for x, y in points2d)
        if len(xyz) < 3: return  # Not enough points to determine lamella tilt
        if len(points) < 2: return  # Points must be made over at least two slices
        points = np.array(xyz).T

        # https://math.stackexchange.com/questions/99299/best-fitting-plane-given-a-set-of-points
        centroid = np.mean(points, axis=1, keepdims=True)
        U, S, Vh = np.linalg.svd(points - centroid)
        normal = normalised(U[:,-1])
        # Make normal point "up"
        normal *= np.sign(np.dot(normal, np.array((0, 1, 0))))
        return normal, centroid.T

    plt.ion()
    plt.show(block=True)


def cell(tomogram_filename):
    tomogram = mrcfile.read(tomogram_filename)
    w, h, d = tomogram.shape
    fig, ax = plt.subplots(figsize=(8, 8 * h / d))
    i = w // 2 // 10 * 10
    artist = ax.imshow(tomogram[i,:,:], cmap='gray')

    def changeslice(newi):
        nonlocal i
        if not (0 <= newi < tomogram.shape[0]): return
        i = newi
        artist.set_data(tomogram[i,:,:])
        print(f'Slice {i}/{tomogram.shape[0]}')
        setline()
        draw_ellipse()

    points = {}
    line, = ax.plot([], [], marker='o', linestyle='', color='blue')
    ellipse, = ax.plot([], [], 'r.')

    def setline():
        nonlocal i
        xy = points[i] if i in points else []
        line.set_data([x for x, y in xy], [y for x, y in xy])

    def draw_ellipse():
        nonlocal i
        if i not in points:
            ellipse.set_data([], [])
            return
        # Fit ellipse
        X = np.array([x for x, y in points[i]]).reshape(-1, 1)
        Y = np.array([y for x, y in points[i]]).reshape(-1, 1)
        A = np.hstack([X**2, X * Y, Y**2, X, Y])
        b = np.ones_like(X)
        soln = np.linalg.lstsq(A, b, rcond=None)[0].squeeze()
        A, B, C, D, E = soln
        F = -1
        print('The ellipse is given by {0:.3}x^2 + {1:.3}xy+{2:.3}y^2+{3:.3}x+{4:.3}y = 1'.format(*soln))
        B2m4AC = B ** 2 - 4 * A * C
        xo, yo = ((2 * C * D - B * E) / B2m4AC,
                  (2 * A * E - B * D) / B2m4AC)
        print(f'The ellipse is centered at {xo, yo}')
        if not (0 <= xo < h) or not (0 <= yo < d):
            print('Ellipse center lies out of image.')
        L = 2 * (A * E ** 2 + C * D ** 2 - B * D * E + B2m4AC * F)
        R = np.sqrt((A - C) ** 2 + B ** 2)
        a = -np.sqrt(L * (A + C + R)) / B2m4AC
        b = -np.sqrt(L * (A + C - R)) / B2m4AC
        if a < b: a, b = b, a
        c = np.sqrt(a ** 2 - b ** 2)
        e = c / a
        print(f'Eccentricity: {e}')
        xx, yy = np.meshgrid(np.linspace(0, d, 100),
                             np.linspace(0, h, 100))
        coeffs = np.array([xx ** 2, xx * yy, yy ** 2, xx, yy])
        zz = np.tensordot(soln, coeffs, axes=(0, 0))
        # ax.contour(xx, yy, zz, levels=[1], colors=('r'), linewidths=2)
        t = np.linspace(0, 2 * np.pi, 100)
        theta = -np.arctan(B / (C - A - np.sqrt((A - C) ** 2 + B ** 2)))
        print(f'theta = {np.degrees(theta)}°')
        def f(x, y):
            return (x - xo) * np.cos(theta) + (y - yo) * np.sin(theta)
        def g(x, y):
            return (xo - x) * np.sin(theta) + (y - yo) * np.cos(theta)
        def fi(x, y):
            return x * np.cos(theta) - y * np.sin(theta) + xo
        def gi(x, y):
            return x * np.sin(theta) + y * np.cos(theta) + yo
        # for all x, y: fi(f(x, y), g(x, y)) = x
        #               gi(f(x, y), g(x, y)) = y
        x = a * np.cos(t)
        y = b * np.sin(t)
        ellipse.set_data(fi(x, y), gi(x, y))

    def onclick(event):
        p = event.xdata, event.ydata
        if event.button == LMB:
            if i in points:
                points[i].append(p)
            else:
                points[i] = [p]
            setline()

    def onkeydown(event):
        nonlocal i
        if event.key == 'up':
            changeslice(i + 10)
        if event.key == 'down':
            changeslice(i - 10)
        if event.key == '0':  # Print
            if i in points and len(points[i]) >= 4:
                draw_ellipse()

    cids = [
        fig.canvas.mpl_connect('button_press_event', onclick),
        fig.canvas.mpl_connect('key_press_event', onkeydown),
    ]

    plt.ion()
    plt.show(block=True)

def stratify_particles(n, t, b):
    ''' `n` shall be a vector normal to the plane of the lamella.
        `t`, `b` shall be points on the top, bottom surface of the lamella.
        `particles` shall be a `DataFrame` of particles.
    '''


if '--lamella' in sys.argv:
    lamella(tomogram_filename, data_fn)
if '--cell' in sys.argv:
    cell(tomogram_filename)

