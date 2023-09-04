#!/lmb/home/jhooker/anaconda3/envs/stratify/bin/python
import os
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import mrcfile
import starfile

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
    return v / mag(v)

def mag(v):
    return np.sqrt(np.sum(v ** 2))

class Stratify:

    cmap = plt.get_cmap('viridis')  # Colormap for FIB damage

    def __init__(self, tomogram_filename: str, data_fn: str):
        self.tn, ext = os.path.splitext(os.path.basename(tomogram_filename))
        self.load_tomogram(tomogram_filename)
        self.load_data(data_fn)
        self.init_model()
        self.init_artists()
        plt.rcParams["keymap.fullscreen"].remove('f')  # For our own use
        self.cids = [
            self.fig.canvas.mpl_connect('button_press_event', self.onclick),
            self.fig.canvas.mpl_connect('key_press_event', self.onkeydown),
        ]
        self.draw_particles(self.particles)

    def load_tomogram(self, tomogram_filename: str):
        self.tomogram = mrcfile.read(tomogram_filename)
        w, h, d = self.tomogram.shape
        with mrcfile.open(tomogram_filename) as mrc:
            cella = mrc.header.cella
            x, y, z = np.round(  np.array((cella.x, cella.y, cella.z))
                               / np.array((d, h, w)), decimals=3)
            assert x == y == z, "Tomogram pixel spacing is different in X,Y,Z!"
            self.tomogram_angpix = x

    def load_data(self, data_fn: str):
        self.data = data_fn and starfile.read(data_fn)
        self.particles = self.data and self.data['particles']
        if self.particles is not None:
            if 'rlnMicrographName' not in self.particles:
                fix_particles(self.particles)
            these = self.particles['rlnMicrographName'] == self.tn
            self.particles = self.particles[these]
        self.scale = 1
        if self.data is not None:
            def get_pixel_size(og):
                this = self.data['optics']['rlnOpticsGroup'] == og
                return self.data['optics']['rlnImagePixelSize'][this].values[0]
            self.scale = self.particles['rlnOpticsGroup'] \
                .apply(get_pixel_size).to_numpy() / self.tomogram_angpix

    def init_artists(self):
        w, h, d = self.tomogram.shape
        self.istep = 10
        self.i = d // 2 // self.istep * self.istep  # Center to the nearest step
        self.fig = plt.figure(self.tn, figsize=(8, 8 * w / h))
        self.ax = self.fig.gca()
        self.artist = self.ax.imshow(self.tomogram[:,:,self.i], cmap='gray')
        self.overlay = self.ax.imshow(np.zeros((w, h)), cmap=self.cmap, alpha=0, vmin=0, vmax=1)
        hi = self.cmap(1.)
        self.uline,       = self.ax.plot([], [], marker='^', linestyle='',  color=hi)
        self.dline,       = self.ax.plot([], [], marker='v', linestyle='',  color=hi)
        self.uplane_line, self.dplane_line = self.ax.plot([], [], [], [],
                                                          linestyle='-', color=hi)
        self.scatter = self.ax.scatter([], [], marker='o', color='white', linewidths=0)

    def init_model(self):
        self.uplane = None
        self.dplane = None
        self.upoints = {}
        self.dpoints = {}
        self.model_is_flat = False

    def default_model(self):
        w, h, d = self.tomogram.shape
        uplane = np.array((0, 1, 0)), np.array([(h/2,   w/3, d/2)])
        dplane = np.array((0, 1, 0)), np.array([(h/2, 2*w/3, d/2)])
        return uplane, dplane

    def default_particles(self):
        w, h, d = self.tomogram.shape
        step = 25
        y = np.arange(0, h + 1, step)
        z = np.arange(0, w + 1, step)
        yz = np.array(np.meshgrid(y, z)).T
        x = np.full((len(y), len(z), 1), self.i)
        xyz = np.dstack((x, yz)).T.reshape(3, -1)
        N = len(y) * len(z)
        assert xyz.shape == (3, N)
        return xyz

    def setuline(self):
        xy = self.upoints[self.i] if self.i in self.upoints else []
        self.uline.set_data([x for x, y in xy], [y for x, y in xy])

    def setdline(self):
        xy = self.dpoints[self.i] if self.i in self.dpoints else []
        self.dline.set_data([x for x, y in xy], [y for x, y in xy])

    def draw_particles(self, particles, *, DEBUG=False):
        if DEBUG:
            self.scatter.set_alpha(0.5)
            xyz = self.default_particles()
        elif particles is None:
            return
        else:
            # Show all particles within half a step of this slice
            near = self.istep // 2
            these = np.abs(particles['rlnCoordinateX'] * self.scale - self.i) <= near
            these_particles = particles[these]
            N = len(these_particles)
            print(f'{N} particles within {near} px of slice {self.i}')
            xyz = np.array((these_particles['rlnCoordinateX'],
                            these_particles['rlnCoordinateY'],
                            these_particles['rlnCoordinateZ'])) * self.scale[these]
            assert xyz.shape == (3, N)
            self.scatter.set_offsets(xyz[[1,2],:].T)

        # Position scatter points
        self.scatter.set_offsets(xyz[[1,2],:].T)

        if self.uplane is not None and self.dplane is not None:
            # Colour scatter points
            damage = self.particle_surface_proximity(xyz)
            self.scatter.set_color(self.cmap(1 - damage))

    def reorder(self, v):
        return v[[2,0,1]]

    def onclick(self, event):
        p = event.xdata, event.ydata
        if event.button == LMB:
            if self.i in self.upoints:
                self.upoints[self.i].append(p)
            else:
                self.upoints[self.i] = [p]
            self.setuline()
        if event.button == RMB:
            if self.i in self.dpoints:
                self.dpoints[self.i].append(p)
            else:
                self.dpoints[self.i] = [p]
            self.setdline()

    def changeslice(self, newi: int):
        w, h, d = self.tomogram.shape
        if not 0 <= newi < d: return
        self.i = newi
        self.artist.set_data(self.tomogram[:,:,self.i])
        print(f'Slice {self.i}/{d}')
        self.draw_model()

    def flatten_model(self):
        self.model_is_flat = True
        if self.uplane is None or self.dplane is None: return
        un, (uc,) = self.uplane
        dn, (dc,) = self.dplane
        n = (un + dn) / 2  # Combine top and bottom normals
        self.uplane = n, (uc,)
        self.dplane = n, (dc,)

    def unflatten_model(self):
        self.model_is_flat = False
        self.update_model()
        # Rather than recalculate the model,
        # it would be cheaper to simply recall it from before we flattened it.

    def update_model(self):
        # if self.uplane is None and self.dplane is None:
        #     self.uplane, self.dplane = self.default_model()
        self.uplane = self.fit_plane(self.upoints)
        self.dplane = self.fit_plane(self.dpoints)
        if self.model_is_flat:
            self.flatten_model()
        self.draw_plane_intersection(self.uplane, self.uplane_line)
        self.draw_plane_intersection(self.dplane, self.dplane_line)

    @staticmethod
    def tilt(plane):
        if plane is not None:
            v, _ = plane
            return np.arccos(np.abs(np.dot(v, np.array((0, 1, 0)))))

    def print_model(self):
        a, b = self.tilt(self.uplane), self.tilt(self.dplane)
        if a is None and b is None: return
        if self.model_is_flat and a is not None and b is not None:
            assert a == b, "Top and bottom planes should be parallel, but aren't!"
            print(f'Lamella is tilted by {np.degrees(a):.1f}°')
        else:
            if a is not None:
                print(f'Top surface of lamella is tilted by {np.degrees(a):.1f}°')
            if b is not None:
                print(f'Bottom surface of lamella is tilted by {np.degrees(b):.1f}°')
        if a is not None and b is not None:
            un, (uc,) = self.uplane
            dn, (dc,) = self.dplane
            un, uc, dn, dc = map(self.reorder, (un, uc, dn, dc))
            # How thick is the lamella at the midpoint of our upper and lower centroids?
            c = (uc + dc) / 2
            c2u = un * (np.dot(un, c) - np.dot(un, uc))
            c2d = dn * (np.dot(dn, c) - np.dot(dn, dc))
            thickness = mag(c2u - c2d)
            print(f'Lamella thickness: {int(thickness)} px'
                  f' = {int(thickness * self.tomogram_angpix / 10)} nm')

    def draw_model(self):
        self.setuline()
        self.setdline()
        self.draw_plane_intersection(self.uplane, self.uplane_line)
        self.draw_plane_intersection(self.dplane, self.dplane_line)
        w, h, d = self.tomogram.shape
        # Color overlay
        if self.uplane is not None and self.dplane is not None:
            yz = np.array(np.meshgrid(np.arange(h), np.arange(w))).T
            x = np.full((h, w, 1), self.i)
            xyz = np.dstack((x, yz))
            un, (uc,) = self.uplane
            dn, (dc,) = self.dplane
            un, uc, dn, dc = map(self.reorder, (un, uc, dn, dc))
            du = np.dot(xyz, un.reshape(3)) - np.dot(un, uc)
            dd = np.dot(dn, dc) - np.dot(xyz, dn.reshape(3))
            damage = np.minimum(du, dd) * self.tomogram_angpix / 10 / 50
            self.overlay.set_alpha(0.2)
            self.overlay.set_data(1 - damage.T)

    def particle_surface_proximity(self, xyz):
        if self.uplane is None or self.dplane is None: return
        un, (uc,) = self.uplane
        dn, (dc,) = self.dplane
        un, uc, dn, dc = map(self.reorder, (un, uc, dn, dc))
        du = np.dot(un, xyz) - np.dot(un, uc)
        dd = np.dot(dn, dc) - np.dot(dn, xyz)
        return np.minimum(du, dd) * self.tomogram_angpix / 10 / 50

    def onkeydown(self, event):
        # NOTE Don't clobber default keypress callbacks!
        # https://matplotlib.org/stable/users/explain/interactive.html#navigation-keyboard-shortcuts
        match event.key:
            case 'up' | 'pageup':
                self.changeslice(self.i + self.istep)
                self.draw_model()
                self.draw_particles(self.particles)
            case 'down' | 'pagedown':
                self.changeslice(self.i - self.istep)
                self.draw_model()
                self.draw_particles(self.particles)
            case 'u':  # Update model
                self.update_model()
                self.draw_model()
                self.print_model()
                self.draw_particles(self.particles)
            case 'f':  # Flatten model
                if not self.model_is_flat:
                    self.flatten_model()
                    print('Model flattened.')
                else:
                    self.unflatten_model()
                    print('Model unflattened.')
                self.draw_model()
                self.print_model()
                self.draw_particles(self.particles)
            case '0':
                # TODO Display histogram of particle proximity to surface
                fig, ax = plt.subplots(1, 1)
                N = len(self.particles)
                ax.hist(self.particles['rlnCoordinateZ'], bins=N // 25)
                plt.show()

    def draw_plane_intersection(self, vc, artist):
        # https://en.wikipedia.org/wiki/Plane–plane_intersection
        if vc is None: return
        v, (c,) = vc
        u = np.array((0, 0, 1))
        uxv = np.cross(u, v)
        h1 = self.i
        h2 = np.dot(v, c.T)
        uv = np.dot(u, v)
        c1 = (h1 - h2 * uv) / (1 - uv ** 2)
        c2 = (h2 - h1 * uv) / (1 - uv ** 2)
        l = np.linspace(-1000, +1000, 2).reshape(-1, 1)
        r = c1 * u + c2 * v + l * uxv
        artist.set_data(r[:,0], r[:,1])

    @staticmethod
    def fit_plane(points: dict):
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

    def execute(self):
        plt.ion()
        plt.tight_layout()
        plt.show(block=True)


def cell(tomogram_filename):
    tomogram = mrcfile.read(tomogram_filename)
    w, h, d = tomogram.shape
    fig, ax = plt.subplots(figsize=(12, 12 * h / d))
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
        # Ellipse equation: A X^2 + B XY + C Y^2 + D X + E Y = F
        A, B, C, D, E = soln
        F = -1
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
    routine = Stratify(tomogram_filename, data_fn)
    routine.execute()
if '--cell' in sys.argv:
    cell(tomogram_filename)
