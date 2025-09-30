#!/lmb/home/jhooker/anaconda3/envs/stratify/bin/python
'''
usage:

    stratify.py <tomogram directory> <data.star>

'''
import os
import sys
import glob
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.artist as artist
import PyQt5
import numpy as np
import mrcfile
import starfile
import pandas as pd
import itertools
from typing import Optional
import time

if pd.__version__ == '2.1.0':
    raise Exception(f'This version of pandas ({pd.__version__})'
                    ' is known to cause issues for starfile!')

np.seterr(invalid='raise')

LMB, MMB, RMB = map(mpl.backend_bases.MouseButton, (1, 2, 3))

# ZYX
YX, ZX, ZY = 0, 1, 2

ELLIPSE_VIEW = YX
SIDE_VIEWS = (ZX, ZY)

def normalised(v: np.ndarray) -> np.ndarray:
    return v / mag(v)

def mag(v):
    return np.sqrt(np.sum(v ** 2))

class Stratify:

    damage_layer_nm = 50

    recognised_tomogram_suffixes = ['mrc', 'rec']

    continuous_cmap = plt.get_cmap('viridis')  # To indicate e.g. FIB damage
    discrete_cmap   = plt.get_cmap('tab20')    # To indicate e.g. class number

    def __init__(self, tomograms_directory: str, data: dict = None):
        self.tomograms_directory = tomograms_directory.rstrip('/')
        if not os.path.isdir(self.tomograms_directory):
            raise f'{self.tomograms_directory} is not a directory!'
        self.data = data or {}  # data.copy()?
        self.tomo = 'particles' in self.data and 'rlnTomoName' in self.data['particles']  # Are we using --tomo in RELION?
        if not self.tomo and 'particles' in self.data \
        and 'rlnMicrographName' not in self.data['particles']:
            self.fix_missing_rlnMicrographName()

        plt.rcParams['toolbar'] = 'None'
        self.tomograms = sorted(itertools.chain.from_iterable(
            glob.glob(f'{self.tomograms_directory}/*.{suffix}')
            for suffix in self.recognised_tomogram_suffixes))
        self.figscale = 6
        self.fig = plt.figure('Stratify', figsize=(1, 1))
        self.fig.canvas.manager.window.move(200, 200)
        self.viewaxis = 0
        self.load_tomogram(self.tomograms[0])
        self.init_models()
        self.init_artists(viewaxis=0)
        self.draw_title()
        self.init_interaction()
        self.init_modes()
        self.draw_particles()
        self.update_model()
        self.draw_model()
        self.draw_ellipse()
        self.draw_cell_axis_point()
        self.draw_ellipse_control_points()
        self.reshape_window()
        self.PARTICLE_INDEX = None

    def init_modes(self, ellipse_mode = False, surface_mode = False):
        self.ELLIPSE_MODE = ellipse_mode
        self.SURFACE_MODE = surface_mode

    def draw_title(self):
        w, h = self.figsize()
        try:
            y = 1.0 - 0.2 / h
        except ZeroDivisionError as err:
            print(err)
            y = 1.0
        self.fig.gca().set_title(self.tn, color='white', loc='center', y=y,
                                 verticalalignment='top',
                                 zorder=100,  # Draw title last
                                              # (assuming there are fewer than 100 other things to draw)
                                 path_effects=[pe.withStroke(linewidth=4, foreground='black')])

    # Methods for notifying the user.

    @staticmethod
    def warn(msg):
        '''Warn the user.'''
        print(msg)

    @staticmethod
    def inform(msg):
        '''Inform the user.'''
        print(msg)

    def get_ellipse_control_points(self, i):
        if  self.tn in self.ellipse_control_points \
        and i       in self.ellipse_control_points[self.tn]:
            return self.ellipse_control_points[self.tn][i]
        return []

    def draw_ellipse_control_points(self):
        if self.viewaxis != ELLIPSE_VIEW: return
        xy = self.get_ellipse_control_points(self.slice_index())
        line = self.ellipse_control_points_line
        line.set_data([x for x, y in xy], [y for x, y in xy])

    def get_ellipse_center(self, A, B, C, D, E, F) -> tuple[float, float]:
        ''' Solve for ellipse center.
        '''
        discriminant = B ** 2 - 4 * A * C
        return (2 * C * D - B * E) / discriminant, \
               (2 * A * E - B * D) / discriminant

    def fit_ellipse(self, i: Optional[int] = None):

        i = self.slice_index() if i is None else i
        ctrl_pts = self.get_ellipse_control_points(i)
        # Abort if there aren't enough control points
        if len(ctrl_pts) < 4:
            return

        # Fit ellipse to control points
        X = np.array([x for x, y in ctrl_pts]).reshape(-1, 1)
        Y = np.array([y for x, y in ctrl_pts]).reshape(-1, 1)
        A = np.hstack([X**2, X * Y, Y**2, X, Y])
        b = np.ones_like(X)
        # Ellipse equation: A X^2 + B XY + C Y^2 + D X + E Y = F
        A, B, C, D, E = np.linalg.lstsq(A, b, rcond=None)[0].squeeze()
        F = -1
        return A, B, C, D, E, F

    def draw_ellipse(self):

        if (solution := self.fit_ellipse()) is None:
            self.ellipse_line  .set_data([], [])
            self.ellipse_center.set_data([], [])
            return

        A, B, C, D, E, F = solution

        # Draw the center of the ellipse
        xo, yo = self.get_ellipse_center(A, B, C, D, E, F)
        w, h, d = self.tomogram.shape
        if not 0 <= xo < d \
        or not 0 <= yo < h:
            self.warn('Ellipse center lies out of frame.')
        self.ellipse_center.set_data([xo], [yo])

        # xx, yy = np.meshgrid(np.linspace(0, d, 100),
        #                      np.linspace(0, h, 100))
        # coeffs = np.array([xx ** 2, xx * yy, yy ** 2, xx, yy])
        # zz = np.tensordot((A, B, C, D, E), coeffs, axes=(0, 0))

        # Parameterise ellipse line

        match self.eccentricity(A, B, C, D, E, F):
            case None:
                self.ellipse_line  .set_data([], [])
                self.ellipse_center.set_data([], [])
                return
            case a, b, e:
                # self.inform(f'Eccentricity: {e}')
                t = np.linspace(0, 2 * np.pi, 100)
                x = a * np.cos(t)
                y = b * np.sin(t)

        theta = -np.arctan(B / (C - A - np.sqrt((A - C) ** 2 + B ** 2)))
        # self.inform(f'\N{Greek small letter theta} = {np.degrees(theta)}°')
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
        self.ellipse_line.set_data(fi(x, y), gi(x, y))

    def eccentricity(self, A, B, C, D, E, F):
        discriminant = B ** 2 - 4 * A * C
        L = 2 * (A * E ** 2 + C * D ** 2 - B * D * E + discriminant * F)
        # TODO Ensure that these sqrt calls do not generate RuntimeWarnings.
        try:
            R =  np.sqrt((A - C) ** 2 + B ** 2)
            a = -np.sqrt(L * (A + C + R)) / discriminant
            b = -np.sqrt(L * (A + C - R)) / discriminant
        except FloatingPointError as err:
            # print(err)
            return
        if a < b: a, b = b, a
        c = np.sqrt(a ** 2 - b ** 2)
        e = c / a
        return a, b, e

    def summarise_ellipse(self):
        self.inform('Ellipse summary:')

        tn = self.tn
        if tn not in self.ellipse_control_points \
        or len(self.ellipse_control_points[tn]) < 2:
            self.inform('Not enough control points.')
            return

        ellipse_origins = []
        for i, points in self.ellipse_control_points[self.tn].items():
            if (solution := self.fit_ellipse(i)) is None: continue
            A, B, C, D, E, F = solution
            x, y = self.get_ellipse_center(A, B, C, D, E, F)
            ellipse_origins.append(np.array((x, y, i)))
            self.inform(f'The ellipse at z = {float(i)} is centered at {x, y}')

        cell_axis = self.compute_cell_axis()
        if cell_axis is not None:
            v, c = cell_axis
            print(f'Cell axis has direction {v}')
            return v

    def compute_cell_axis(self):

        tn = self.tn
        if tn not in self.ellipse_control_points \
        or len(self.ellipse_control_points[tn]) < 2:
            return

        ellipse_origins = []
        for i, points in self.ellipse_control_points[self.tn].items():
            if (solution := self.fit_ellipse(i)) is None: continue
            A, B, C, D, E, F = solution
            x, y = self.get_ellipse_center(A, B, C, D, E, F)
            ellipse_origins.append(np.array((x, y, i)))

        # For testing
        # points = np.array([[280.65427501, 323.65476572, 249.,        ], \
        #                    [267.50716414, 335.95105251, 236.,        ], \
        #                    [276.21227568, 343.07100887, 230.,        ], \
        #                    [257.12348732, 325.71815523, 186.,        ],])
        # v, c = self.fit_line(points)

        try:
            v, c = self.fit_line(np.array(ellipse_origins))
            return v, c
        except Exception as err:
            # self.warn(err)
            return

    def draw_cell_axis_point(self):

        cell_axis = self.compute_cell_axis()
        if cell_axis is None:
            self.cell_axis_point.set_data([], [])
            return

        v, c = cell_axis

        # Where do the cell axis and the viewing plane meet?

        # Viewing plane
        vp = np.array((0, 0,      1))  # Normal vector
        cp = np.array((0, 0, self.slice_index()))  # View origin as arbitrary point

        meet = self.line_plane_intersection((v, c), (vp, cp))
        if meet is None:
            self.warn(f'The cell axis {v} is orthogonal to the viewing plane!')
            self.cell_axis_point.set_data([], [])
        else:
            x, y, z = meet
            assert np.isclose(z, self.slice_index())
            self.cell_axis_point.set_data([x], [y])
            self.text.set_position((x, y))
            self.text.set_text(f'{x:.1f}, {y:.1f}')
            self.text.set_horizontalalignment('left')

    def line_plane_intersection(self, L, P):
        ''' Determine where a plane and a line meet.
        
            The line  L is defined by a point and a direction vector.
            The plane P is defined by a point and a normal vector.

            v     The direction vector of the line.
            c     A point on the line.
            vp    The normal vector of the plane.
            cp    A point on the plane.
            
            Return the meeting point,
            or `None` if the line is parallel to the plane.
        '''
        # https://stackoverflow.com/questions/5666222/3d-line-plane-intersection
        v,  c  = L
        vp, cp = P
        if vp.dot(v) == 0:
            return
        t = (vp.dot(cp) - vp.dot(c)) / vp.dot(v)
        return c + v * t

    def fix_missing_rlnMicrographName(self):
        def infer_micrographname(imagename):
            parts = imagename.split('/')
            return parts[parts.index('subtomo') + 1]
        self.data['particles']['rlnMicrographName'] \
            = self.data['particles']['rlnImageName'].apply(infer_micrographname)

    @property
    def optics(self):
        return self.data['optics']

    @property
    def particles(self):
        return self.data['particles']

    @property
    def TomoNameKey(self) -> str:
        return 'rlnTomoName' if self.tomo or self.isRELION5() else 'rlnMicrographName'

    def init_interaction(self):
        self.DISPLAY_MOUSE_COORDINATES = False
        # Reclaim some keys for our own use
        plt.rcParams["keymap.save"].remove('s')
        plt.rcParams["keymap.save"].remove('ctrl+s')
        plt.rcParams["keymap.fullscreen"].remove('f')  
        plt.rcParams["keymap.xscale"].remove('k')
        plt.rcParams["keymap.home"].remove('r')
        plt.rcParams["keymap.yscale"].remove('l')
        plt.rcParams["keymap.quit"].remove('q')
        self.cids = [
            self.fig.canvas.mpl_connect('button_press_event',  self.onclick  ),
            self.fig.canvas.mpl_connect(   'key_press_event',  self.onkeydown),
            self.fig.canvas.mpl_connect( 'key_release_event',  self.onkeyup  ),
            self.fig.canvas.mpl_connect('motion_notify_event', self.onmove  ),
            self.fig.canvas.mpl_connect(      'scroll_event',  self.onscroll ),
        ]
        self.PRIMED2QUIT = False

    def get_current_particles(self):
        these = self.data['particles'][self.TomoNameKey] == self.tn
        return self.data['particles'][these]

    def particles_in_current_tomogram(self):
        if self.data:
            tomoname = self.data['particles'][self.TomoNameKey].copy()
            if self.isRELION5():
                tomoname = tomoname.apply(lambda tn: f'rec_{tn}.mrc')
            return tomoname == os.path.basename(self.tn)

    def fn2tn(self, fn, suffix='mrc'):
        return fn.split('/')[-1].removesuffix(f'.{suffix}')

    def tn2fn(self, tn, suffix='mrc'):
        return f'{self.tomograms_directory}/{tn}.{suffix}'

    def load_tomogram(self, fn: str):
        self.tn = fn
        self.tomogram = mrcfile.read(fn)
        w, h, d = self.tomogram.shape
        with mrcfile.open(fn) as mrc:
            cella = mrc.header.cella
            x, y, z = np.round(  np.array((cella.x, cella.y, cella.z))
                               / np.array((d, h, w)), decimals=3)
            assert x == y == z, "Tomogram pixel spacing is different in X,Y,Z!"
            self.tomogram_angpix = x
        i = self.tomograms.index(fn)
        if self.data:
            n = self.particles_in_current_tomogram().value_counts().get(True, 0)
            self.inform(f'Loaded tomogram {i+1}/{len(self.tomograms)} ({self.tn}) ' \
                        f'with {n} particles.')
        else:
            self.inform(f'Loaded tomogram {i+1}/{len(self.tomograms)} ({self.tn}).')

    def draw_stuff(self):
        self.draw_slice()
        self.draw_particles()
        self.draw_model()
        self.draw_ellipse()
        self.draw_cell_axis_point()
        self.draw_ellipse_control_points()
        self.focus.set_offsets(np.array(()).reshape(0, 2))  # TODO Hide, rather than just set empty offsets.

    def init_artists(self, viewaxis: int = 2, istep: int = 1):
        self.viewaxis = viewaxis
        assert self.viewaxis in range(3)
        self.istep = istep
        self.ijk = list(self.tomogram.shape[i] // 2 // self.istep * self.istep for i in range(3))
                        # Center to the nearest step
        img = self.slice_tomogram()
        assert self.canvas_size(self.viewaxis, self.tomogram.shape) \
            == tuple(reversed(img.shape))

        w, h = img.shape
        ax = self.fig.gca()
        vmin, vmax = self.clim()
        self.artist  = ax.imshow(img, interpolation='none',
                                 cmap='gray', vmin=vmin, vmax=vmax)
        self.overlay = ax.imshow(np.zeros((w, h)),
                                 cmap=self.continuous_cmap,
                                 alpha=0.0, vmin=0.0, vmax=1.0)
        ax.set_xticks(())
        ax.set_yticks(())
        xlabel, ylabel = self.xylabels()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        hi = self.continuous_cmap(1.0)
    
        # Surface Mode
        self.plane_intersections = ax.plot([], [],
                                           [], [], linestyle='-', color=hi)
        self.markers = (*ax.plot([], [], marker='^', markersize=8, linestyle='', color=hi),
                        *ax.plot([], [], marker='v', markersize=8, linestyle='', color=hi))

        # Particles
        self.scatter = ax.scatter([], [], marker='o', s=100, color='white', linewidths=1, label='Particles')
        self.focus = ax.scatter([], [], marker='o', s=300, color='red', linewidths=1, facecolors='none')
        # https://matplotlib.org/stable/gallery/lines_bars_and_markers/scatter_with_legend.html
        ax.legend(handles=[self.scatter], loc='upper right')

        # General display
        self.mouse_text = ax.text(0, 0, '', color='lime')
        self.text = ax.text(w, h, '', color='lime', horizontalalignment='right')

        # Display the viewaxis in the lower right corner
        self.axes_text = ax.text(x=w - 40, y=h - 40, s=f'{xlabel}{ylabel}',
                                 fontsize=12, color='white',
                                #  transform=ax.transAxes,
                                #  horizontalalignment='right', verticalalignment='top',
                                 path_effects=[pe.withStroke(linewidth=4, foreground='black')])
        w, h = self.canvas_size(self.viewaxis, self.tomogram.shape)

        # Ellipse model
        self.ellipse_line,                = ax.plot([], [], 'r-')
        self.ellipse_center,              = ax.plot([], [], 'r+')
        self.ellipse_control_points_line, = ax.plot([], [], marker='o', linestyle='', color='blue')
        self.cell_axis_point,             = ax.plot([], [], marker='+', color='lime')
        return ax

    def xylabels(self, viewaxis: int = None) -> tuple[str, str]:
        assert viewaxis is None and self.viewaxis in range(3) or viewaxis in range(3)
        viewaxis = self.viewaxis if viewaxis is None else viewaxis
        return tuple(('XY', 'XZ', 'YZ')[self.viewaxis])

    def canvas_size(self, viewaxis: int, shape: tuple[int, int, int]) \
    -> tuple[int, int]:
        assert viewaxis in range(3)
        j, k = (viewaxis + 1) % 3, \
               (viewaxis - 1) % 3
        if j < k: j, k = k, j
        x, y = shape[j], shape[k]
        return x, y

    def figsize(self) -> tuple[float, float]:
        ''' Figure size (in inches).
        '''
        w, h, d = self.tomogram.shape
        match self.viewaxis:
            case 0: figh, figw = h, d  # YX
            case 1: figh, figw = w, d  # ZX
            case 2: figh, figw = w, h  # ZY
        return self.figscale * figw / 600, \
               self.figscale * figh / 600

    @property
    def i(self): return self.ijk[0]

    @i.setter
    def i(self, value: int): self.ijk[0] = value

    @property
    def j(self): return self.ijk[1]

    @j.setter
    def j(self, value: int): self.ijk[0] = value

    @property
    def k(self): return self.ijk[2]

    @k.setter
    def k(self, value: int): self.ijk[0] = value

    def slice_tomogram(self) -> np.ndarray:
        ''' Return the current slice of the current tomogram.
        '''
        w, h, d = self.tomogram.shape
        match self.viewaxis:
            case 0: return self.tomogram[self.i,:,:]  # YX
            case 1: return self.tomogram[:,self.j,:]  # ZX
            case 2: return self.tomogram[:,:,self.k]  # ZY

    def init_models(self):
        tns = self.tomograms
        # Initialise lamella models
        self.pertomopointlists = {tn: [{}, {}] for tn in tns}
        self.pertomomodels = {tn: [None, None] for tn in tns}
        self.pertomo_model_is_flat = {tn: False for tn in tns}
        # TODO Add ability to save & load point lists
        if 'surfaces' in self.data:
            for _, row in self.data['surfaces'].iterrows():
                tn = row['Tomogram']
                face = {'Upper': 0, 'Lower': 1}.get(row['SurfaceType'])
                n, c = (np.array(eval(v)) for v in (row['Normal'], row['Centroid']))
                if tn in self.pertomomodels:
                    self.pertomomodels[tn][face] = n, c

        # Initialise ellipse models
        self.ellipse_control_points = {tn: {} for tn in tns}

    def default_model(self):
        w, h, d = self.tomogram.shape
        P0 = np.array((0, 0, 1)), np.array((h/2, d/2,   w/3))
        P1 = np.array((0, 0, 1)), np.array((h/2, d/2, 2*w/3))
        return P0, P1

    def default_particles(self):
        w, h, d = self.tomogram.shape
        step = 25
        y = np.arange(0, h + 1, step)
        z = np.arange(0, w + 1, step)
        yz = np.array(np.meshgrid(y, z)).T
        x = np.full((len(y), len(z), 1), self.slice_index())
        xyz = np.dstack((x, yz)).T.reshape(3, -1)
        N = len(y) * len(z)
        assert xyz.shape == (3, N)
        return xyz

    def draw_points(self, points: dict[int, np.ndarray], artist: artist.Artist):
        # Only draw points in ZY view
        if self.viewaxis != ZY \
        or self.slice_index() not in points \
        or not points[self.slice_index()]:
            return self.undraw_points(artist)

        xy = np.array(points[self.slice_index()]).T
        artist.set_data(xy[0], xy[1])

    def undraw_points(self, artist: artist.Artist):
        artist.set_data((), ())

    def draw_particles(self, *, LATTICE=False, COLOR_RANDOMLY=False):

        # self.scatter.set_offsets([[],[]])
        # self.scatter.set_color([[],[]])
        # self.scatter.set_alpha([[],[]])

        if LATTICE:
            xyz = self.default_particles()
        elif 'particles' not in self.data:
            return
        else:
            # Show all particles within 5 pixels of this slice
            hownear = 5
            these = self.near_current_slice(hownear)
            particles2render = self.particles[these]
            N = len(particles2render)
            if False:
                print(f'{N} particles within {hownear} px of slice {self.slice_index()}')
            scale = self.per_particle_scale()[these]
            keys = self.rlnCenteredCoordinateAngstKeys() if self.isRELION5() else \
                   self.rlnCoordinateKeys()
            xyz = np.array(tuple(particles2render[keys[i]] for i in range(3)))
            assert xyz.shape == (3, N)
            if self.isRELION5():
                xyz /= self.tomogram_angpix  # A to px
                w, h, d = self.tomogram.shape
                xyz[0] += d / 2
                xyz[1] += h / 2
                xyz[2] += w / 2
                # print('xyz', '\n',
                #     xyz[0].min(), xyz[0].max(), '\n',
                #     xyz[1].min(), xyz[1].max(), '\n',
                #     xyz[2].min(), xyz[2].max(), '\n')
            else:
                xyz *= scale

        # Position scatter points
        ij = ((0,1), (0,2), (1,2))[self.viewaxis]
        offsets = xyz[ij,:].T
        # print('offsets', '\n',
        #       offsets[0].min(), offsets[0].max(), '\n',
        #       offsets[1].min(), offsets[1].max(), '\n')
        self.scatter.set_offsets(offsets)

        # Colour scatter points
        if COLOR_RANDOMLY:
            self.scatter.set_color(self.random_colors(N))
        elif self.particlesAreClassified():
            i = self.particles[these]['rlnClassNumber'] - 1
            colors = self.discrete_cmap(i % len(self.discrete_cmap.colors))
            self.scatter.set_color(colors)
            self.scatter.set_edgecolor(colors)
        elif not all(x is None for x in self.current_model):
            nanometers = self.tomogram_angpix / 10
            prox = self.surface_proximity(xyz.T, self.tn) * nanometers
            self.scatter.set_color(self.continuous_cmap(1 - prox / 50))
        else:
            self.scatter.set_color('white')

        # Set alpha
        if LATTICE:
            self.scatter.set_alpha(0.5)
        else:
            # NOTE Rather than using self.scatter.set_alpha, which can be problematic,
            # we just modify the alpha channel and use self.scatter.set_color
            if self.isRELION5():
                n = self.max_slice_index()
                a = particles2render[self.rlnCenteredCoordinateAngst()] / self.tomogram_angpix + n / 2
                x = np.abs(a - self.slice_index()).to_numpy()
            else:
                x = np.abs(particles2render[self.rlnCoordinate()] * scale - self.slice_index()).to_numpy()
            colors = self.scatter.get_facecolor()
            if colors.shape[0] == 1:
                colors = colors.repeat(N).reshape(N, 4)
            renderlimit = 5  # in tomogram pixels
            colors[:,3] = np.clip(1 - x / renderlimit, 0, 1)
            self.scatter.set_color((0, 0, 0, 0))
            self.scatter.set_edgecolor(colors)

    def particlesAreClassified(self):
        assert 'particles' in self.data
        return 'rlnClassNumber' in self.particles

    def random_colors(self, N):
        return np.clip(np.random.randn(N, 3) / 3 + 0.5, 0, 1)

    def near_current_slice(self, hownear):
        ''' Return a binary mask of which particles are "near" the "current" slice
            (for some definition of "near" and "current").
        '''
        scale = self.per_particle_scale()
        try:
            those_in_tomogram = self.particles_in_current_tomogram()
            # print('self.slice_index()', self.slice_index())
            # print('scale', scale)
            # print('self.particles[self.rlnCoordinate()]', self.particles[self.rlnCoordinate()])
            # print('self.particles[self.rlnCoordinate()].max()', (self.particles[self.rlnCoordinate()]).max())
            # print('self.particles[self.rlnCoordinate()].min()', (self.particles[self.rlnCoordinate()]).min())
            # print('self.particles[self.rlnCoordinate()].mean()', (self.particles[self.rlnCoordinate()]).mean())
            if self.isRELION5():
                n = self.max_slice_index()
                a = (self.particles[self.rlnCenteredCoordinateAngst()] / 10 + n / 2)
                nearness = np.abs(a - self.slice_index())
            else:
                nearness = np.abs(self.particles[self.rlnCoordinate()] * scale - self.slice_index())
            those_near_slice = nearness <= hownear
            return those_in_tomogram & those_near_slice
        except KeyError as err:
            if err.args == (self.rlnCoordinate(),):
                print(err.args)
                exit()

    def isRELION5(self):
        # TODO Detect this more intelligently / reliably
        return any(key in self.particles.columns.tolist()
                   for key in self.rlnCenteredCoordinateAngstKeys())

    def rlnCoordinateKeys(self):
        return tuple(f'rlnCoordinate{x}' for x in 'XYZ')

    def rlnCenteredCoordinateAngstKeys(self):
        return tuple(f'rlnCenteredCoordinate{x}Angst' for x in 'XYZ')

    def rlnCoordinate(self, viewaxis: int = None) -> str:
        assert viewaxis is None and self.viewaxis in range(3) or viewaxis in range(3)
        viewaxis = self.viewaxis if viewaxis is None else viewaxis
        return self.rlnCoordinateKeys()[2-viewaxis]

    def rlnCenteredCoordinateAngst(self, viewaxis: int = None) -> str:
        assert viewaxis is None and self.viewaxis in range(3) or viewaxis in range(3)
        viewaxis = self.viewaxis if viewaxis is None else viewaxis
        return self.rlnCenteredCoordinateAngstKeys()[2-viewaxis]

    @property
    def current_model(self):
        return self.pertomomodels[self.tn]

    @current_model.setter
    def current_model(self, value):
        self.pertomomodels[self.tn] = value

    def onclick(self, event):
        self.defuse_quit()

        p = event.xdata, event.ydata  # Canvas coordinates
        pl0, pl1 = self.pertomopointlists[self.tn]

        match event.button:
            case mpl.backend_bases.MouseButton(1):  # LMB
                if self.viewaxis == ELLIPSE_VIEW and self.ELLIPSE_MODE:
                    self.add_ellipse_control_point(p)
                    self.draw_ellipse()
                    self.draw_cell_axis_point()
                    self.draw_ellipse_control_points()
                if self.viewaxis == ZY and self.SURFACE_MODE:
                    # TODO Remove ZY requirement for viewaxis
                    self.add_point(self.slice_index(), p, pl0)
                    self.draw_points(pl0, self.markers[0])

            case mpl.backend_bases.MouseButton(2):  # MMB
                self.scroll()

            case mpl.backend_bases.MouseButton(3):  # RMB
                if self.viewaxis == ZY and self.SURFACE_MODE:
                    self.add_point(self.slice_index(), p, pl1)
                    self.draw_points(pl1, self.markers[1])

    def add_ellipse_control_point(self, p: tuple[int, int]):
        if self.tn not in self.ellipse_control_points:
            self.ellipse_control_points[self.tn] = {}
        if self.i not in self.ellipse_control_points[self.tn]:
            self.ellipse_control_points[self.tn][self.i] = []
        ctrl_pts = self.ellipse_control_points[self.tn][self.i]
        ctrl_pts.append(p)

    def onmove(self, event):
        if self.DISPLAY_MOUSE_COORDINATES:
            self.show_mouse_text(event)
        else:
            self.hide_mouse_text()

    def show_mouse_text(self, event):
        self.DISPLAY_MOUSE_COORDINATES = True
        w, h = self.canvas_size(self.viewaxis, self.tomogram.shape)
        scale = 6 / self.figscale
        x, y =     event.x * scale, \
                h - event.y * scale
        self.mouse_text.set_position((x, y))
        self.mouse_text.set_text(f'{x:.1f} {y:.1f}')

    def hide_mouse_text(self):
        self.DISPLAY_MOUSE_COORDINATES = False
        self.mouse_text.set_text('')

    def onscroll(self, event):
        self.defuse_quit()
        match event.button:
            case 'up':
                self.increment_slice()
            case 'down':
                self.decrement_slice()

    def add_point(self, i: int, point: tuple[float, float], pointlist: list[tuple[float, float]]):
        pointlist[i] = pointlist.get(i, [])
        pointlist[i].append(point)

    def change_slice(self, i: int):
        n = self.max_slice_index()
        if i < 0:
            i += n
        if not 0 <= i < n:
            return
        self.ijk[self.viewaxis] = i
        self.draw_slice()
        w, h, d = self.tomogram.shape
        # self.inform(f'Slice {i}/{(w, h, d)[self.viewaxis]}')
        self.draw_model()
        self.draw_ellipse()
        self.draw_cell_axis_point()
        self.draw_ellipse_control_points()

    def draw_slice(self):
        img = self.slice_tomogram()
        self.artist.set_data(img)
        w, h = img.shape
        self.artist.set_extent((0 - 0.5, h - 0.5, w - 0.5, 0 - 0.5))

    def change_viewaxis(self, axis: Optional[int] = None):

        match axis:
            case int(axis):
                self.viewaxis = axis
            case None:
                self.viewaxis += 1
        self.viewaxis %= 3

        self.reshape_window()
        self.visit_particle_at_index(self.PARTICLE_INDEX)
        self.draw_slice()
        self.draw_model()
        self.write_viewaxis()
        self.draw_particles()
        self.draw_ellipse()
        self.draw_cell_axis_point()
        self.draw_ellipse_control_points()

    def write_viewaxis(self):
        xlabel, ylabel = self.xylabels()
        self.axes_text.set_text(f'{xlabel}{ylabel}')

    def rotate_tomogram(self, axes=(0, 1)):
        # self.tomogram = self.tomogram.transpose(axes)
        self.tomogram = np.rot90(self.tomogram, axes=axes)
        self.reshape_window()
        self.i %= (n := self.max_slice_index())
        self.draw_slice()
        self.draw_model()
        self.draw_particles()
        self.draw_ellipse()
        self.draw_cell_axis_point()
        self.draw_ellipse_control_points()

    def reshape_window(self, delta_inches: float = 0):
        self.figscale += delta_inches
        self.fig.set_size_inches(self.figsize())
        self.draw_title()

    def clim(self):
        mu = self.tomogram.mean()
        sigma = self.tomogram.std()
        return mu - 6 * sigma, \
               mu + 6 * sigma

    def flatten_model(self):
        self.pertomo_model_is_flat[self.tn] = True
        if self.current_model[0] is None \
        or self.current_model[1] is None: return
        (n0, c0), (n1, c1) = self.current_model
        n = (n0 + n1) / 2  # Combine top and bottom normals
        self.current_model = (n, c0), (n, c1)

    def unflatten_model(self):
        self.pertomo_model_is_flat[self.tn] = False
        self.update_model()
        # Rather than recalculate the model,
        # it would be cheaper to simply recall it from before we flattened it.

    def update_model(self, *, DEBUG=False):
        # if self.current_model[0] is None and self.current_model[1] is None:
        if DEBUG:
            self.current_model = self.default_model()
        else:
            P0 = self.fit_plane(self.pertomopointlists[self.tn][0])
            P1 = self.fit_plane(self.pertomopointlists[self.tn][1])
            self.current_model = P0, P1
            if self.pertomo_model_is_flat[self.tn]:
                self.flatten_model()
        self.draw_plane_intersection(self.current_model[0], self.plane_intersections[0])
        self.draw_plane_intersection(self.current_model[1], self.plane_intersections[1])

    def visit_next_particle(self):
        if self.PARTICLE_INDEX is None: return print('No focus!')
        self.visit_particle_at_index(self.PARTICLE_INDEX + 1)

    def visit_previous_particle(self):
        if self.PARTICLE_INDEX is None: return print('No focus!')
        self.visit_particle_at_index(self.PARTICLE_INDEX - 1)

    def visit_particle_at_index(self, i: int):
        if i is None:
            self.focus.set_offsets(np.array(()).reshape(0, 2))
            return
        n = self.particles_in_current_tomogram().value_counts().get(True, 0)
        if not n:
            return print('No particle to focus on!')
        i %= n
        self.PARTICLE_INDEX = i
        print(f'Focusing on particle #{i+1}')
        p = self.particle_at_index(i)
        self.move_view_to_particle(p)

    @staticmethod
    def tilt(plane):
        n, _ = plane
        up = np.array((0, 0, 1))
        return np.arccos(np.abs(np.dot(n, up)))

    def summarise_lamella(self):
        a, b = map(lambda x: None if x is None else self.tilt(x), self.current_model)
        if a is None and b is None: return
        if self.pertomo_model_is_flat[self.tn] and a is not None and b is not None:
            assert a == b, "Top and bottom planes should be parallel, but aren't!"
            (v0, c0), (v1, c1) = self.current_model
            print(f'Lamella normal vector: {v0}')
            print(f'Lamella is at angle of {np.degrees(a):.1f}°')
            thickness = self.lamella_thickness()
            print(f'Lamella thickness: {int(thickness)} px'
                  f' = {int(thickness * self.tomogram_angpix / 10)} nm')
            return v0, thickness
        else:
            if a is not None:
                print(f'Top surface of lamella is tilted by {np.degrees(a):.1f}°')
            if b is not None:
                print(f'Bottom surface of lamella is tilted by {np.degrees(b):.1f}°')

    def draw_model(self):
        if not self.SURFACE_MODE: return
        self.draw_points(self.pertomopointlists[self.tn][0], self.markers[0])
        self.draw_points(self.pertomopointlists[self.tn][1], self.markers[1])
        self.draw_plane_intersection(self.current_model[0], self.plane_intersections[0])
        self.draw_plane_intersection(self.current_model[1], self.plane_intersections[1])
        self.draw_overlay()

    def undraw_model(self):
        self.undraw_points(self.markers[0])
        self.undraw_points(self.markers[1])
        self.undraw_plane_intersection(self.plane_intersections[0])
        self.undraw_plane_intersection(self.plane_intersections[1])
        self.undraw_overlay()

    def draw_overlay(self):
        h, w = self.canvas_size(self.viewaxis, self.tomogram.shape)
        self.overlay.set_extent((0 - 0.5, h - 0.5, w - 0.5, 0 - 0.5))
        if any(thing is None for thing in self.current_model) \
        or self.viewaxis != ZY:
            return self.undraw_overlay()
        yz = np.array(np.meshgrid(np.arange(h), np.arange(w))).T
        x = np.full((h, w, 1), self.slice_index())
        xyz = np.dstack((x, yz))
        nanometers = self.tomogram_angpix / 10
        prox = self.surface_proximity(xyz, self.tn)
        data = 1.0 - prox.T * nanometers / self.damage_layer_nm
        assert data.max() <= 1.0
        self.overlay.set_data(data)
        self.overlay.set_alpha(0.2)

    def undraw_overlay(self):
        h, w = self.canvas_size(self.viewaxis, self.tomogram.shape)
        self.overlay.set_data(np.zeros((h, w)))
        self.overlay.set_alpha(0.0)

    def surface_proximity(self, xyz, tn):
        ''' How close (in px) to the lamella surface are the particles?
        '''
        assert xyz.shape[-1] == 3, xyz.shape
        d0 = d1 = np.ones(xyz.shape[:-1]) * np.inf
        model = self.pertomomodels[tn]
        if model[0] is not None:
            n0, c0 = model[0]
            d0 = np.abs(np.dot(xyz - c0, n0))
        if model[1] is not None:
            n1, c1 = model[1]
            d1 = np.abs(np.dot(xyz - c1, n1))
        return np.minimum(d0, d1)

    def lamella_thickness(self):
        ''' How thick (in px) is the lamella
            at the midpoint of our upper and lower centroids?
        '''
        if self.current_model[0] is None \
        or self.current_model[1] is None: return
        (n0, c0), (n1, c1) = self.current_model
        c = (c0 + c1) / 2
        c2c0 = n0 * np.dot(n0, c - c0)
        c2c1 = n1 * np.dot(n1, c - c1)
        return mag(c2c0 - c2c1)

    def increment_slice(self):
        n = self.max_slice_index()
        if self.slice_index() == n - 1: return
        self.change_slice(self.slice_index() + self.istep)
        self.draw_model()
        self.draw_particles()
    
    def decrement_slice(self):
        if self.slice_index() == 0: return
        self.change_slice(self.slice_index() - self.istep)
        self.draw_model()
        self.draw_particles()

    def slice_index(self) -> int:
        return self.ijk[self.viewaxis]

    def max_slice_index(self) -> int:
        return self.tomogram.shape[self.viewaxis]

    def onkeydown(self, event):
        if event.key != 'q':
            self.defuse_quit()
        # NOTE Don't clobber default keypress callbacks!
        # https://matplotlib.org/stable/users/explain/interactive.html#navigation-keyboard-shortcuts
        match event.key:
            case 'R':  # i.e. shift+r
                self.reshape_window()
            case '=' | '+':
                self.reshape_window(+1)
            case '-' | '_':
                self.reshape_window(-1)
            case 'q':
                self.maybe_quit()
            case 'up' | 'pageup':
                self.increment_slice()
            case 'down' | 'pagedown':
                self.decrement_slice()
            case '0' | 'home':
                self.change_slice(0)
            case '$' | 'end':
                self.change_slice(-1)
            case 'x':
                self.change_viewaxis(self.viewaxis + 1)
            case 'v':
                # Toggle "particle-viewing mode"
                self.toggle_particle_viewing_mode()
            case '>':
                self.visit_next_particle()
            case '<':
                self.visit_previous_particle()
            case 'u':
                # Remove last upper point added on this slice
                self.remove_point(0)
                self.draw_model()
                self.draw_particles()
            case 'U':
                # Remove last lower point added on this slice
                self.remove_point(1)
                self.draw_model()
                self.draw_particles()
            case 'r':  # Reload model
                self.update_model()
                self.draw_model()
                self.summarise_lamella()
                self.draw_particles()
            case 'X':  # Delete model
                raise NotImplementedError()
            case 'f':  # Flatten/unflatten model
                self.toggle_flat_model()
                self.draw_model()
                self.summarise_lamella()
                self.draw_particles()
            case '1':
                self.switch_tomogram(-1)
            case '2':
                self.switch_tomogram(+1)
            case '!':
                self.rotate_tomogram()
            case 'h':
                self.write_depth_to_data()
                self.display_depth_histogram()
            case 'ctrl+s':
                self.save()
            case 'e':
                self.toggle_ellipse_mode()
            case 's':
                self.toggle_surface_mode()
            case ' ':
                self.summarise()
            case 'shift':
                self.show_mouse_text(event)
            case other:
                # XXX Maybe handle this?
                pass

    def onkeyup(self, event):
        match event.key:
            case 'shift':
                self.hide_mouse_text()

    def toggle_particle_viewing_mode(self):
        self.PARTICLE_INDEX = 0 if self.PARTICLE_INDEX is None else None
        # Assuming there actually *are* particles.
        self.visit_particle_at_index(self.PARTICLE_INDEX)

    def current_particle(self):
        these = self.particles_in_current_tomogram()
        ptcls = self.particles[these]
        return ptcls.iloc[self.PARTICLE_INDEX]

    def particle_at_index(self, i: int):
        these = self.particles_in_current_tomogram()
        ptcls = self.particles[these]
        return ptcls.iloc[i]

    def move_view_to_particle(self, p):
        w, h, d = self.tomogram.shape
        # xyz = p[self.rlnCenteredCoordinateAngst()] / self.tomogram_angpix + (w, h, d)[self.viewaxis] / 2
        # print(x)
        # return
        keys = self.rlnCenteredCoordinateAngstKeys() if self.isRELION5() else \
                self.rlnCoordinateKeys()
        xyz = np.array(tuple(p[keys[i]] for i in range(3)))
        if self.isRELION5():
            xyz /= self.tomogram_angpix  # A to px
            w, h, d = self.tomogram.shape
            xyz[0] += d / 2
            xyz[1] += h / 2
            xyz[2] += w / 2
        self.change_slice(int(xyz[::-1][self.viewaxis]))# // 5 * 5)

        # Position scatter points
        ij = ((0,1), (0,2), (1,2))[self.viewaxis]
        offsets = xyz.reshape(1, 3)[:,ij]
        self.focus.set_offsets(offsets)
        self.draw_particles()

    def toggle_ellipse_mode(self):
        self.ELLIPSE_MODE = not self.ELLIPSE_MODE
        print(f"{self.ELLIPSE_MODE and 'Activating' or 'Deactivating'} Ellipse Mode.")
        if self.ELLIPSE_MODE:
            if self.viewaxis != ELLIPSE_VIEW:
                self.change_viewaxis(ELLIPSE_VIEW)  # Go to ellipse view
            self.draw_ellipse()
            self.draw_cell_axis_point()
            self.draw_ellipse_control_points()

    def toggle_surface_mode(self):
        self.SURFACE_MODE = not self.SURFACE_MODE
        print(f"{self.SURFACE_MODE and 'Activating' or 'Deactivating'} Surface Mode.")
        if self.SURFACE_MODE:
            if self.viewaxis != ZY:
                self.change_viewaxis(ZY)
            self.draw_model()
        else:
            self.undraw_model()

    def summarise(self):
        ''' Print information for models in this tomogram.
        '''
        self.flatten_model()

        lamella_summary = self.summarise_lamella()
        if lamella_summary is not None:
            lam_vec, _ = lamella_summary
        else:
            print('No lamella model.')
            lam_vec = None

        cell_summary = self.summarise_ellipse()
        if cell_summary is not None:
            cell_vec = cell_summary
        else:
            print('No cell model.')
            cell_vec = None
        
        if lam_vec is not None and cell_vec is not None:
            inner = np.dot(lam_vec, cell_vec)  # Inner product
            a = np.arccos(np.abs(inner))
            print(f'Lamella and cell have dot-product {inner}, '
                    f'meaning they are at an angle of {np.degrees(a)}°.')

    def save(self):
        self.write_depth_to_data()
        self.write_surface_models_to_data()
        fn, _ = PyQt5.QtWidgets.QFileDialog.getSaveFileName(
            self.fig.canvas.parent(), caption="Save data to STAR file")
        if not fn:
            pass
        elif type(fn) is str:
            starfile.write(self.format_data(), fn, overwrite=True)
            print(f'Saved to {fn}')
        else:
            print(f'Warning: could not interpret file name: "{fn}"')

    def maybe_quit(self):
        if self.PRIMED2QUIT:
            plt.close(self.fig)
        else:
            self.prime_quit()

    def prime_quit(self):
        print('Really quit? (q to confirm)')
        self.PRIMED2QUIT = True

    def defuse_quit(self):
        self.PRIMED2QUIT = False

    def format_data(self):
        data = self.data.copy()
        for block in data.values():
            for colname in block.keys():
                for i, item in enumerate(block[colname]):
                    if isinstance(item, np.ndarray):
                        block[colname][i] = self.format_array(item)
        return data

    def toggle_flat_model(self):
        if not self.pertomo_model_is_flat[self.tn]:
            self.flatten_model()
            print('Model flattened.')
        else:
            self.unflatten_model()
            print('Model unflattened.')

    def remove_point(self, upper_or_lower: int):
        pointlist = self.pertomopointlists[self.tn][upper_or_lower]
        if self.slice_index() in pointlist and pointlist[self.slice_index()]:
            pointlist[self.slice_index()].pop()
        self.update_model()

    def switch_tomogram(self, increment: int):
        fns = self.tomograms
        i = fns.index(self.tn)
        self.tn = fns[(i + increment) % len(fns)]
        self.load_tomogram(self.tn)
        self.draw_title()
        self.artist.set_clim(self.clim())
        self.draw_stuff()

    def write_depth_to_data(self):
        particles = self.particles
        scale = self.per_particle_scale()[:,None]
        xyz = scale * np.array(particles[self.rlnCoordinateKeys()])
        if 'Depth' not in self.data['particles']:
            self.data['particles']['Depth'] = np.inf
        nanometers = self.tomogram_angpix / 10
        for tn in self.tomograms:
            these = self.data['particles'][self.TomoNameKey] == tn
            self.data['particles'].loc[these, 'Depth'] \
                = self.surface_proximity(xyz[these], tn) * nanometers

    def per_particle_scale(self):
        N = len(self.particles)
        if self.tomo:
            if 'optics' not in self.data:
                scale = 1
                print(f'Warning: no optics block. Scale set to {scale}.')
            else:
                if self.isRELION5():
                    scale = self.tomogram_angpix
                else:
                    scale = self.optics['rlnImagePixelSize'][0] \
                        / self.optics['rlnTomoSubtomogramBinning'][0] / self.tomogram_angpix
            return scale * np.ones(N)
        else:
            return self.particles['rlnDetectorPixelSize'] \
                .to_numpy().reshape(N) / self.tomogram_angpix

    def write_surface_models_to_data(self):

        def models():
            for tn, (upper, lower) in self.pertomomodels.items():
                match upper:
                    case n, c: yield tn, 'Upper', n, c
                match lower:
                    case n, c: yield tn, 'Lower', n, c

        tn, st, n, c = zip(*models())
        surfaces = {'Tomogram': tn, 'SurfaceType': st, 'Normal': n, 'Centroid': c}
        self.data['surfaces'] = pd.DataFrame(surfaces)

    @staticmethod
    def format_array(arr: np.ndarray, separator=',', precision=6):
        spec = f'.{precision}f'
        return f'[{separator.join(format(x, spec) for x in arr)}]'

    def display_depth_histogram(self):
        particles = self.get_current_particles()
        N = len(particles)
        fig = plt.figure('Depth distribution')
        fig.gca().hist(particles['Depth'], bins=N // 25)
        plt.show()

    def draw_plane_intersection(self, vc: tuple[np.ndarray, np.ndarray], artist: artist.Artist):
        # https://en.wikipedia.org/wiki/Plane–plane_intersection
        if self.viewaxis != 2 or vc is None:
            return self.undraw_plane_intersection(artist)
        v, c = vc
        u = np.array((1, 0, 0))
        uxv = np.cross(u, v)
        h1 = self.slice_index()
        h2 = np.dot(v, c)
        uv = np.dot(u, v)
        c1 = (h1 - h2 * uv) / (1 - uv ** 2)
        c2 = (h2 - h1 * uv) / (1 - uv ** 2)
        w, h = self.slice_tomogram().shape
        a = uxv
        b = u * c1 + v * c2
        x = (np.linspace(0, h, 2)[:,None] - b[1]) / a[1]
        y = a * x + b
        assert np.allclose(np.array((y[0,0], y[0,1], y[1,0], y[1,1])),
                           np.array((self.slice_index(),    0.0, self.slice_index(),      h)))
        artist.set_data(y[:,(1,2)].T)

    def undraw_plane_intersection(self, artist: artist.Artist):
        artist.set_data((), ())

    @staticmethod
    def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ''' Determine the line that best fits a collection of points.
            Return the line's direction vector and a point along the line.
        '''
        match points.shape:
            case n, 3:
                if n < 2:
                    raise Exception(f'Too few points: {points.shape}!')
            case _:
                raise Exception(f'points has wrong shape: {points.shape}')

        # https://stackoverflow.com/questions/2298390/fitting-a-line-in-3d
        m = points.mean(axis=0)
        # Do SVD on the mean-centered data (essentially least-squares fitting).
        U, S, V = np.linalg.svd(M := points - m)
        # V[0] is the first principal component
        # i.e. the direction vector of the line of best fit.
        return normalised(V[0]), m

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
        up = np.array((0, 0, 1))
        normal *= np.sign(np.dot(normal, up))  # Make normal point "up"
        return normal.reshape(3), centroid.reshape(3)

    def scroll(self):
        for i in range(self.max_slice_index()):
            time.sleep(0.010)
            self.change_slice(i)
            self.draw_particles()
            self.fig.canvas.flush_events()

    def execute(self):
        plt.ion()
        # plt.tight_layout()
        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)
        plt.show(block=True)


if __name__ == '__main__':

    # plt.imshow(plt.get_cmap('tab10')(np.arange(16) % 10).reshape(16, 1, 4))
    # plt.show()
    # exit()

    if any(h in sys.argv for h in ('--help', '-h')):
        print(__doc__)
        exit()

    try:
        _, tomogram_directory, star_filename, *args = sys.argv
        data = starfile.read(star_filename, always_dict=True)
        # if not isinstance(data, dict):
        #     data = {'': data}
    except ValueError:
        try:
            _, tomogram_directory, *args = sys.argv
            data = {}
        except ValueError:
            print(__doc__)
            exit()

    routine = Stratify(tomogram_directory, data)
    routine.execute()

