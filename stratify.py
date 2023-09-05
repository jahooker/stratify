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

    def __init__(self, data_fn: str, where2look: str = None):
        self.where2look = where2look.rstrip('/')
        assert os.path.isdir(self.where2look), f'{self.where2look} is not a directory!'
        self.data = starfile.read(data_fn)
        if 'rlnMicrographName' not in self.data['particles']:
            fix_particles(self.data['particles'])
        tns = sorted(set(self.data['particles']['rlnMicrographName']))
        self.tn = tns[0]
        self.load_particles()
        self.load_tomogram(self.lookfor(self.tn))
        def get_pixel_size(og):
                this = self.data['optics']['rlnOpticsGroup'] == og
                return self.data['optics']['rlnImagePixelSize'][this].values[0]
        self.scale = self.particles['rlnOpticsGroup'] \
            .apply(get_pixel_size).to_numpy() / self.tomogram_angpix
        self.init_models()
        self.init_artists()
        # Reclaim some keys for our own use
        plt.rcParams["keymap.fullscreen"].remove('f')  
        plt.rcParams["keymap.xscale"].remove('k')
        plt.rcParams["keymap.home"].remove('r')
        self.cids = [
            self.fig.canvas.mpl_connect('button_press_event', self.onclick),
            self.fig.canvas.mpl_connect('key_press_event', self.onkeydown),
        ]
        self.draw_particles(self.particles)
        self.keepalive = []
        self.tb = None

    def get_current_particles(self):
        these = self.data['particles']['rlnMicrographName'] == self.tn
        return self.data['particles'][these]

    def current_particle_selection(self):
        return self.data['particles']['rlnMicrographName'] == self.tn

    def load_tomogram(self, fn: str):
        self.tomogram = mrcfile.read(fn)
        w, h, d = self.tomogram.shape
        with mrcfile.open(fn) as mrc:
            cella = mrc.header.cella
            x, y, z = np.round(  np.array((cella.x, cella.y, cella.z))
                               / np.array((d, h, w)), decimals=3)
            assert x == y == z, "Tomogram pixel spacing is different in X,Y,Z!"
            self.tomogram_angpix = x
        print(f'Loaded {fn}')

    def lookfor(self, tn: str):
        return f'{self.where2look}/{tn}.mrc'

    def load_new_tomogram(self, tn: str):
        self.tn = tn
        self.load_tomogram(self.lookfor(tn))
        self.particles = self.get_current_particles()
        def get_pixel_size(og):
            this = self.data['optics']['rlnOpticsGroup'] == og
            return self.data['optics']['rlnImagePixelSize'][this].values[0]
        self.scale = self.particles['rlnOpticsGroup'] \
            .apply(get_pixel_size).to_numpy() / self.tomogram_angpix
        self.artist.set_data(self.tomogram[:,:,self.i])
        self.draw_particles(self.particles)
        self.draw_model()

    def load_particles(self):
        self.particles = self.data and self.data['particles']
        if self.particles is not None:
            if 'rlnMicrographName' not in self.particles:
                fix_particles(self.particles)
            these = self.particles['rlnMicrographName'] == self.tn
            self.particles = self.particles[these]

    def init_artists(self):
        w, h, d = self.tomogram.shape
        self.istep = 10
        self.i = d // 2 // self.istep * self.istep  # Center to the nearest step
        self.fig = plt.figure('Stratify', figsize=(8, 8 * w / h))
        ax = self.fig.gca()
        self.artist  = ax.imshow(self.tomogram[:,:,self.i],
                                 cmap='gray')
        self.overlay = ax.imshow(np.zeros((w, h)),
                                 cmap=self.cmap, alpha=0, vmin=0.0, vmax=1.0)
        ax.set_xlabel('Y')
        ax.set_ylabel('Z')
        hi = self.cmap(1.0)
        self.markers = (*ax.plot([], [], marker='^', linestyle='', color=hi),
                        *ax.plot([], [], marker='v', linestyle='', color=hi))
        self.plane_intersections = ax.plot([], [], [], [], linestyle='-', color=hi)
        self.scatter = ax.scatter([], [], marker='o', color='white', linewidths=0)

    def init_models(self):
        tns = sorted(set(self.data['particles']['rlnMicrographName']))
        self.pertomopointlists = {tn: [{}, {}] for tn in tns}
        self.pertomomodels = {tn: [None, None] for tn in tns}
        self.pertomo_model_is_flat = {tn: False for tn in tns}

    def default_model(self):
        w, h, d = self.tomogram.shape
        P0 = np.array((0, 0, 1)), np.array((h/2,   w/3, d/2))
        P1 = np.array((0, 0, 1)), np.array((h/2, 2*w/3, d/2))
        return P0, P1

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

    def draw_points(self, points, artist):
        xy = np.array(points.get(self.i, []))
        artist.set_data([x for x, y in xy], [y for x, y in xy])

    def draw_particles(self, particles, *, DEBUG=False):
        if DEBUG:
            self.scatter.set_alpha(0.5)
            xyz = self.default_particles()
        else:
            # Show all particles within half a step of this slice
            near = self.istep // 2
            scale = particles['rlnDetectorPixelSize'] / self.tomogram_angpix
            these = np.abs(particles['rlnCoordinateX'] * scale - self.i) <= near
            these_particles = particles[these]
            N = len(these_particles)
            print(f'{N} particles within {near} px of slice {self.i}')
            xyz = np.array((these_particles['rlnCoordinateX'],
                            these_particles['rlnCoordinateY'],
                            these_particles['rlnCoordinateZ'])) \
                * scale[these].to_numpy().reshape(1, N)
            assert xyz.shape == (3, N)

        # Position scatter points
        self.scatter.set_offsets(xyz[[1,2],:].T)

        # Colour scatter points
        if self.pertomomodels[self.tn][0] is None \
        or self.pertomomodels[self.tn][1] is None:
            self.scatter.set_color('white')
        else:
            nanometers = self.tomogram_angpix / 10
            prox = self.surface_proximity(xyz.T) * nanometers
            self.scatter.set_color(self.cmap(1 - prox / 50))

    def onclick(self, event):
        p = event.xdata, event.ydata
        if event.button == LMB:
            if self.i in self.pertomopointlists[self.tn][0]:
                self.pertomopointlists[self.tn][0][self.i].append(p)
            else:
                self.pertomopointlists[self.tn][0][self.i] = [p]
            self.draw_points(self.pertomopointlists[self.tn][0], self.markers[0])
        if event.button == RMB:
            if self.i in self.pertomopointlists[self.tn][1]:
                self.pertomopointlists[self.tn][1][self.i].append(p)
            else:
                self.pertomopointlists[self.tn][1][self.i] = [p]
            self.draw_points(self.pertomopointlists[self.tn][1], self.markers[1])

    def changeslice(self, newi: int):
        w, h, d = self.tomogram.shape
        if not 0 <= newi < d: return
        self.i = newi
        self.artist.set_data(self.tomogram[:,:,self.i])
        print(f'Slice {self.i}/{d}')
        self.draw_model()

    def flatten_model(self):
        self.pertomo_model_is_flat[self.tn] = True
        if self.pertomomodels[self.tn][0] is None or self.pertomomodels[self.tn][1] is None: return
        n0, c0 = self.pertomomodels[self.tn][0]
        n1, c1 = self.pertomomodels[self.tn][1]
        n = (n0 + n1) / 2  # Combine top and bottom normals
        self.pertomomodels[self.tn][0] = n, c0
        self.pertomomodels[self.tn][1] = n, c1

    def unflatten_model(self):
        self.pertomo_model_is_flat[self.tn] = False
        self.update_model()
        # Rather than recalculate the model,
        # it would be cheaper to simply recall it from before we flattened it.

    def update_model(self):
        # if self.pertomomodels[self.tn][0] is None and self.pertomomodels[self.tn][1] is None:
        #     self.pertomomodels[self.tn][0], self.pertomomodels[self.tn][1] = self.default_model()
        self.pertomomodels[self.tn][0] = self.fit_plane(self.pertomopointlists[self.tn][0])
        self.pertomomodels[self.tn][1] = self.fit_plane(self.pertomopointlists[self.tn][1])
        if self.pertomo_model_is_flat[self.tn]:
            self.flatten_model()
        self.draw_plane_intersection(self.pertomomodels[self.tn][0], self.plane_intersections[0])
        self.draw_plane_intersection(self.pertomomodels[self.tn][1], self.plane_intersections[1])

    @staticmethod
    def tilt(plane):
        if plane is not None:
            v, _ = plane
            return np.arccos(np.abs(np.dot(v, np.array((0, 0, 1)))))

    def print_model(self):
        a, b = (self.tilt(self.pertomomodels[self.tn][0]),
                self.tilt(self.pertomomodels[self.tn][1]))
        if a is None and b is None: return
        if self.pertomo_model_is_flat[self.tn] and a is not None and b is not None:
            assert a == b, "Top and bottom planes should be parallel, but aren't!"
            print(f'Lamella is tilted by {np.degrees(a):.1f}°')
        else:
            if a is not None:
                print(f'Top surface of lamella is tilted by {np.degrees(a):.1f}°')
            if b is not None:
                print(f'Bottom surface of lamella is tilted by {np.degrees(b):.1f}°')
        if a is not None and b is not None:
            thickness = self.lamella_thickness()
            print(f'Lamella thickness: {int(thickness)} px'
                  f' = {int(thickness * self.tomogram_angpix / 10)} nm')

    def draw_model(self):
        self.draw_points(self.pertomopointlists[self.tn][0], self.markers[0])
        self.draw_points(self.pertomopointlists[self.tn][1], self.markers[1])
        self.draw_plane_intersection(self.pertomomodels[self.tn][0], self.plane_intersections[0])
        self.draw_plane_intersection(self.pertomomodels[self.tn][1], self.plane_intersections[1])
        self.draw_overlay()

    def draw_overlay(self):
        w, h, d = self.tomogram.shape
        if self.pertomomodels[self.tn][0] is None \
        or self.pertomomodels[self.tn][1] is None:
            self.overlay.set_data(np.zeros((w, h)))
            self.overlay.set_alpha(0)
            return
        yz = np.array(np.meshgrid(np.arange(h), np.arange(w))).T
        x = np.full((h, w, 1), self.i)
        xyz = np.dstack((x, yz))
        nanometers = self.tomogram_angpix / 10
        prox = self.surface_proximity(xyz)
        self.overlay.set_alpha(0.2)
        self.overlay.set_data(1 - prox.T * nanometers / 50)

    def surface_proximity(self, xyz):
        ''' How close (in px) to the lamella surface are the particles?
        '''
        assert xyz.shape[-1] == 3, xyz.shape
        d0 = d1 = np.zeros(xyz.shape[:-1])
        if self.pertomomodels[self.tn][0] is not None:
            n0, c0 = self.pertomomodels[self.tn][0]
            d0 = np.dot(xyz - c0, n0)
        if self.pertomomodels[self.tn][1] is not None:
            n1, c1 = self.pertomomodels[self.tn][1]
            d1 = np.dot(c1 - xyz, n1)
        return np.minimum(d0, d1)

    def lamella_thickness(self):
        ''' How thick (in px) is the lamella
            at the midpoint of our upper and lower centroids?
        '''
        if self.pertomomodels[self.tn][0] is None or self.pertomomodels[self.tn][1] is None: return
        (n0, c0), (n1, c1) = self.pertomomodels[self.tn][0], self.pertomomodels[self.tn][1]
        c = (c0 + c1) / 2
        c2c0 = n0 * np.dot(n0, c - c0)
        c2c1 = n1 * np.dot(n1, c - c1)
        return mag(c2c0 - c2c1)

    def onkeydown(self, event):
        # NOTE Don't clobber default keypress callbacks!
        # https://matplotlib.org/stable/users/explain/interactive.html#navigation-keyboard-shortcuts
        match event.key:
            case 'up' | 'pageup' | 'k':
                self.changeslice(self.i + self.istep)
                self.draw_model()
                self.draw_particles(self.particles)
            case 'down' | 'pagedown' | 'j':
                self.changeslice(self.i - self.istep)
                self.draw_model()
                self.draw_particles(self.particles)
            case 'r':  # Reload model
                self.update_model()
                self.draw_model()
                self.print_model()
                self.draw_particles(self.particles)
            case 'f':  # Flatten model
                if not self.pertomo_model_is_flat[self.tn]:
                    self.flatten_model()
                    print('Model flattened.')
                else:
                    self.unflatten_model()
                    print('Model unflattened.')
                self.draw_model()
                self.print_model()
                self.draw_particles(self.particles)
            case '<':
                tns = sorted(set(self.data['particles']['rlnMicrographName']))
                i = tns.index(self.tn)
                self.tn = tns[(i - 1) % len(tns)]
                self.load_new_tomogram(self.tn)
            case '>':
                tns = sorted(set(self.data['particles']['rlnMicrographName']))
                i = tns.index(self.tn)
                self.tn = tns[(i + 1) % len(tns)]
                self.load_new_tomogram(self.tn)
            case 'w':
                self.write_depth_to_data()
            case 'd':
                self.display_depth_histogram()
            case '1':
                pass
                # if self.tb is None:
                #     fig, ax = plt.subplots(1, 1, figsize=(6, 0.5), num=' ')
                #     self.tb = mpl.widgets.TextBox(ax, 'Open tomogram: ', textalignment='center')
                #     self.tb.on_submit(self.load_tomogram)
                #     def onclose(event): self.tb = None
                #     fig.canvas.mpl_connect('close_event', onclose)
                #     plt.tight_layout()
                #     plt.show()
                # else:
                #     print('Text box is already open.')

    def write_depth_to_data(self):
        particles = self.get_current_particles()
        N = len(particles)
        px = particles['rlnDetectorPixelSize'] \
            .to_numpy().reshape(N, 1)  / self.tomogram_angpix
        xyz = np.array(particles[['rlnCoordinateX',
                                    'rlnCoordinateY',
                                    'rlnCoordinateZ']]) * px
        if 'Depth' not in self.data['particles']:
            self.data['particles']['Depth'] = np.NAN
        these = self.current_particle_selection()
        nanometers = self.tomogram_angpix / 10
        self.data['particles'].loc[these, 'Depth'] \
            = self.surface_proximity(xyz) * nanometers

    def display_depth_histogram(self):
        particles = self.get_current_particles()
        N = len(particles)
        fig = plt.figure('Depth distribution')
        fig.gca().hist(particles['Depth'], bins=N // 25)
        plt.show()

    def draw_plane_intersection(self, vc, artist):
        # https://en.wikipedia.org/wiki/Plane–plane_intersection
        if vc is None:
            artist.set_data([], [])
            return
        v, c = vc
        u = np.array((1, 0, 0))
        uxv = np.cross(u, v)
        h1 = self.i
        h2 = np.dot(v, c)
        uv = np.dot(u, v)
        c1 = (h1 - h2 * uv) / (1 - uv ** 2)
        c2 = (h2 - h1 * uv) / (1 - uv ** 2)
        l = np.linspace(-1000, +1000, 2).reshape(-1, 1)
        r = u * c1 + v * c2 + uxv * l
        artist.set_data(r[:,1], r[:,2])

    @staticmethod
    def fit_plane(points: dict):
        points3d = []
        for x, points2d in points.items():
            points3d.extend((x, y, z) for y, z in points2d)
        if len(points3d) < 3: return  # Not enough points to determine lamella tilt
        if len(points) < 2: return  # Points must be made over at least two slices
        xyz = np.array(points3d).T

        # https://math.stackexchange.com/questions/99299/best-fitting-plane-given-a-set-of-points
        centroid = np.mean(xyz, axis=1, keepdims=True)
        U, S, Vh = np.linalg.svd(xyz - centroid)
        normal = normalised(U[:,-1])
        # Make normal point "up"
        normal *= np.sign(np.dot(normal, np.array((0, 0, 1))))
        return normal.reshape(3), centroid.reshape(3)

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

if __name__ == '__main__':
    _, data_fn, where2look = sys.argv
    routine = Stratify(data_fn, where2look)
    routine.execute()
