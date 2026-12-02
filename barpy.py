# Created by Tobias Geron in Spring 2025 at the University of Toronto


### Imports ###
import numpy as np
import photutils.isophote as phot
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from tqdm.auto import tqdm
import scipy.stats as stats
from scipy.ndimage import rotate, zoom, map_coordinates


### ================= ###
### General functions ###
### ================= ###


def circdiff(angleA, angleB, units = 'deg'):
    '''
    Calculate difference for two angles, accounting for that 360 deg and 1 deg are near each other.
    '''

    if units == 'rad': # if input in rad, convert to deg
        angleA = angleA/np.pi*180
        angleB = angleB/np.pi*180
        
    a = angleA - angleB
    a = (a + 180) % 360 - 180

    if units == 'rad': #if input in rad, convert output back to rad
        a = a/180*np.pi
    return a



### =============== ###
### Ellipse fitting ###
### =============== ###


def fit_ellipses(img, sma0 = np.nan, eps0 = np.nan, pa0 = np.nan, x0 = np.nan, y0 = np.nan, config = None):
    '''
    Guidelines for image:
    Try to centre image on centre of the galaxy. Also, try to fill most of the image with the galaxy, but allow for some empty space near the edges.
    TODO: paralellise mode == 3
    '''
    
    if config == None:
        config = fit_ellipses_config()

    # Just fit ellipses once with initial conditions
    if config.mode == 1:

        assert ~np.isnan(sma0) and ~np.isnan(pa0) and ~np.isnan(eps0), "For config.mode==1, we need initial conditions for sma, pa and eps. If these are unknown, try config.mode = 3 or 4."
        
        isolist, geometry = fit_ellipses_internal(img, sma0, eps0, pa0, x0 = x0, y0 = y0, stepsize = config.stepsize, linear = config.linear, 
                              n_iter = 0, verbose = config.verbose, converge_criteria = config.converge_criteria)

        return isolist, geometry


    
    # Fit ellipses using initial conditions, but let it converge
    elif config.mode == 2:

        assert ~np.isnan(sma0) and ~np.isnan(pa0) and ~np.isnan(eps0), "For config.mode==2, we need initial conditions for sma, pa and eps. If these are unknown, try config.mode = 3 or 4."

        isolist, geometry = fit_ellipses_internal(img, sma0, eps0, pa0, x0 = x0, y0 = y0, stepsize = config.stepsize, linear = config.linear, 
                              n_iter = config.n_iter_converge, verbose = config.verbose)

        
        return isolist, geometry
        

    
    # Randomise initial conditions (eps and pa). Take average of results and try again.
    elif config.mode == 3:

        assert ~np.isnan(sma0), "For config.mode==3, we need initial condition for sma. If this ais unknown, try config.mode = 4."

        
        isolists = []
        geometries = []

        for i in range(config.n_iter):
            eps0 = np.random.uniform(0,1)
            pa0 = np.random.uniform(0,180)


            if config.verbose > 0:
                print(f'Round {i}....')

            try:
                isolist, geometry = fit_ellipses_internal(img, sma0, eps0, pa0, x0 = x0, y0 = y0, stepsize = config.stepsize, linear = config.linear, 
                              n_iter = config.n_iter_converge, verbose = config.verbose)
            except:
                if config.verbose > 0:
                    print(f'No solution found. Continuing.')
                    print(f'')
                continue


            isolists.append(isolist)
            geometries.append(geometry)


            if config.verbose > 0:
                print(f'')


        """
        epss = []
        pas = []

        for isolist in isolists:
            iso = isolist.get_closest(sma0) # Get them at sma0. Alternatively: do median? Do median around sma0?
            epss.append(iso.eps)
            pas.append(iso.pa)

        eps0 = np.mean(epss)
        pa0 = stats.circmean(pa0)/np.pi*180

        eps0_std = np.std(epss)
        pa0_std = stats.circstd(pas)


        if config.verbose > 0:
            print(f'Final round with optimal values...')
            
        isolist, geometry = fit_ellipses_internal(img, sma0, eps0, pa0, x0 = x0, y0 = y0, stepsize = config.stepsize, linear = config.linear, 
                          n_iter = config.n_iter_converge, verbose = config.verbose)


        return isolist, geometry
        """

        return isolists, geometries

        




    # Randomise initial conditions (sma, pa, eps), save results
    elif config.mode == 4:
        isolists = []
        geometries = []

        for i in range(config.n_iter):
            eps0 = np.random.uniform(0,1)
            pa0 = np.random.uniform(0,180)
            sma0 = round(np.random.uniform(img.shape[0]/10,img.shape[0]/3)  / config.stepsize) * config.stepsize 

            if config.verbose > 0:
                print(f'Round {i}....')

            try:
                isolist, geometry = fit_ellipses_internal(img, sma0, eps0, pa0, x0 = x0, y0 = y0, stepsize = config.stepsize, linear = config.linear, 
                              n_iter = config.n_iter_converge, verbose = config.verbose)
            except:
                if config.verbose > 0:
                    print(f'No solution found. Continuing.')
                    print(f'')
                continue


            isolists.append(isolist)
            geometries.append(geometry)


            if config.verbose > 0:
                print(f'')


        return isolists, geometries

            
        
    

class fit_ellipses_config:
    
    def __init__(self):
        self.stepsize = 5
        self.linear = True
        self.n_iter_converge = 5
        self.converge_criteria = [2,2,0.01,0.01]

        self.mode = 2
        self.verbose = 1


        self.n_iter = 5
    

    
    

def fit_ellipses_internal(img, sma0, eps0, pa0, x0 = np.nan, y0 = np.nan, stepsize = 5, linear = True, n_iter = 5, verbose = 1, converge_criteria = [2,2,0.01,0.01]):
    '''
    For the PA's to make sense, we assume images are rotated NWSE (well, not yet).

    img should be a 2D array

    PA0 should be in deg. EoN. (NOT TRUE, SEE BELOW)

    The position angle (in radians) of the semimajor axis in relation to the positive x axis of the image array 
    (rotating towards the positive y axis). Position angles are defined in the range. Avoid using as starting 
    position angle of 0., since the fit algorithm may not work properly. 

    TODO: pix PAs orientation

    linear: (bool) Whether to increase stepsize linearly, or geometrically
    stepsize: if linear == True, then sma_(n+1) = sma_n + stepsize), elif linear == False, then sma_(n+1) = sma_n * (1. + stepsize)

    About sma0:
    The starting value for the semimajor axis length (pixels). This value must not be the minimum or maximum semimajor axis length,
    but something in between. The algorithm can’t start from the very center of the galaxy image because the modelling of elliptical 
    isophotes on that region is poor and it will diverge very easily if not tied to other previously fit isophotes. It can’t start 
    from the maximum value either because the maximum is not known beforehand, depending on signal-to-noise. The sma0 value should 
    be selected such that the corresponding isophote has a good signal-to-noise ratio and a clearly defined geometry.
    '''

    img = np.array(img)

    pa0 = pa0/180*np.pi

    if np.isnan(x0):
        x0 = img.shape[1]/2
    if np.isnan(y0):
        y0 = img.shape[0]/2


    if verbose > 0:
        print(f'Starting conditions: x0 = {x0:.4f}, y0 = {y0:.4f}, sma0 = {sma0:.4f}, eps0 = {eps0:.4f}, pa0 = {pa0/np.pi*180:.4f}')
        


    converged = False
    for i in range(n_iter):
        # Step 1: Don't fix centre, use initial guesses
        geometry = phot.EllipseGeometry(x0=x0, y0=y0, sma = sma0, eps=eps0, pa=pa0, fix_center = False)   
        ellipse = phot.Ellipse(img, geometry)
        isolist = ellipse.fit_image(linear=linear, step = stepsize)
    
        # Step 1.5: Get new guesses
        x0_new = np.median(isolist.x0)
        y0_new = np.median(isolist.y0)
        iso = isolist.get_closest(sma0) # Get them at sma0. Alternatively: do median? Do median around sma0?
        eps0_new = iso.eps
        pa0_new = iso.pa


        # Check if it has converged
        if np.abs(x0-x0_new) < converge_criteria[0] and np.abs(y0-y0_new) < converge_criteria[1] and np.abs(eps0-eps0_new) < converge_criteria[2] and np.abs(pa0-pa0_new) < converge_criteria[3]:
            converged = True

        x0 = x0_new
        y0 = y0_new
        eps0 = eps0_new
        pa0 = pa0_new

        if verbose > 0:
            print(f'Iteration {i}: x0 = {x0:.4f}, y0 = {y0:.4f}, sma0 = {sma0:.4f}, eps0 = {eps0:.4f}, pa0 = {pa0/np.pi*180:.4f}')
        
        if converged:
            break
    

    # Step 2: Fix centre, use converged guesses        
    geometry = phot.EllipseGeometry(x0=x0, y0=y0, sma = sma0, eps=eps0, pa=pa0, fix_center = True)   
    ellipse = phot.Ellipse(img, geometry)
    isolist = ellipse.fit_image(linear=linear, step = stepsize)

    return isolist, geometry




def plot_ellipse_results(isolist, vline = np.nan):
    if type(isolist) == list:
        multiple = True
    else:
        multiple = False

    plt.figure(figsize = (4,6))

    plt.subplot(3,1,1)

    if multiple:
        for iso in isolist:
            plt.plot(iso.sma, iso.intens, c = 'k', alpha = 0.5)
    else:
        plt.errorbar(isolist.sma, isolist.intens, yerr=isolist.int_err, fmt='o', markersize=4)

    if ~np.isnan(vline):
        plt.axvline(vline, ls = '--', c = 'k')
        
    plt.ylabel('Intensity')


    plt.subplot(3,1,2)

    if multiple:
        for iso in isolist:
            plt.plot(iso.sma, iso.eps, c = 'k', alpha = 0.5)
    else:
        plt.errorbar(isolist.sma, isolist.eps, yerr=isolist.ellip_err, fmt='o', markersize=4)

    if ~np.isnan(vline):
        plt.axvline(vline, ls = '--', c = 'k')
        
    plt.ylim(0,1)
    plt.ylabel('Ellipticity')


    plt.subplot(3,1,3)

    if multiple:
        for iso in isolist:
            plt.plot(iso.sma, iso.pa/np.pi*180, c = 'k', alpha = 0.5)
    else:
        plt.errorbar(isolist.sma, isolist.pa/np.pi*180, yerr=isolist.pa_err, fmt='o', markersize=4)

    if ~np.isnan(vline):
        plt.axvline(vline, ls = '--', c = 'k')
        
    plt.ylim(0, 180)
    plt.xlabel('Semimajor Axis Length [pix]')
    plt.ylabel('PA [deg]')

    plt.tight_layout()
    plt.show()



def plot_images(img, isolist, n_ellipses = 10, bar_sma = np.nan):

    model_image = phot.build_ellipse_model(img.shape, isolist)
    residual = img - model_image
    

    # Visualise results
    plt.figure(figsize = (5,5))

    plt.subplot(2,2,1)
    plt.imshow(img, origin='lower')
    plt.title('Data')

    plt.subplot(2,2,2)
    plt.imshow(img, origin='lower')
    plt.title('Data')
    
    smas = np.linspace(np.percentile(isolist.sma,5), np.percentile(isolist.sma,95), n_ellipses)
    for sma in smas:
        iso = isolist.get_closest(sma)
        x, y, = iso.sampled_coordinates()
        plt.plot(x, y, color='white')


    if ~np.isnan(bar_sma):
        iso = isolist.get_closest(bar_sma)
        x, y, = iso.sampled_coordinates()
        plt.plot(x, y, color='red')

    plt.subplot(2,2,3)
    plt.imshow(model_image, origin='lower')
    plt.title('Ellipse Model')

    plt.subplot(2,2,4)
    plt.imshow(residual, origin='lower')
    plt.title('Residual')

    plt.tight_layout()
    plt.show()




class AveragedIsophoteList:

    def __init__(self, sma, pa, pa_err, eps, ellip_err, intens, int_err, n_averaged):
        self.sma = sma
        self.pa = pa
        self.pa_err = pa_err
        self.eps = eps
        self.ellip_err = ellip_err
        self.intens = intens
        self.int_err = int_err
        self.n_averaged = n_averaged


class SmoothenedIsophoteList:

    def __init__(self, sma, pa, pa_err, eps, ellip_err, intens, int_err):
        self.sma = sma
        self.pa = pa
        self.pa_err = pa_err
        self.eps = eps
        self.ellip_err = ellip_err
        self.intens = intens
        self.int_err = int_err
    


def average_isolists(isolists, min_isolists = None):
    # Find all possible smas
    if min_isolists == None: 
        min_isolists = len(isolists) / 2 # Need at least half
        
    smas = sorted(set(np.concatenate([isolist.sma for isolist in isolists])))#[1:] #Remove the 0
    isos = []
    for sma in smas:
    
        # Find the correct isophote in each isolist
        matching_isophotes = []
        for isolist in isolists:
            idx = np.where(isolist.sma == sma)[0]
            for ix in idx:
                matching_isophotes.append(isolist[ix])
    
    
        isos.append(matching_isophotes)
    
    
    
    eps = np.array([np.mean([j.eps for j in isos[i]]) for i in range(len(isos))])
    ellip_err = np.array([np.sqrt(sum([j.ellip_err**2 for j in isos[i]])) for i in range(len(isos))])
    pa = np.array([stats.circmean([j.pa for j in isos[i]]) for i in range(len(isos))])
    pa_err = np.array([np.sqrt(sum([j.pa_err**2 for j in isos[i]])) for i in range(len(isos))])
    intens = np.array([np.mean([j.intens for j in isos[i]]) for i in range(len(isos))])
    int_err = np.array([np.sqrt(sum([j.int_err**2 for j in isos[i]])) for i in range(len(isos))])
    n_averaged = np.array([len([j for j in isos[i]]) for i in range(len(isos))])

    avg_isolist = AveragedIsophoteList(smas,pa,pa_err,eps,ellip_err,intens,int_err,n_averaged)
    return avg_isolist


def calculate_reduced_chi2(img, isolist):
    '''
    With given isolist, calculate reduced chi2
    '''

    model_image = phot.build_ellipse_model(img.shape, isolist)
    residual = img - model_image

    return sum((residual**2 / img).flatten()) / len(img.flatten())




def select_best_isolist(isolists, img):
    reduced_chi2s = []

    for isolist in isolists:
        rchi2 = calculate_reduced_chi2(img, isolist)
        reduced_chi2s.append(rchi2)


    idx = np.argmin(reduced_chi2s)
    return isolists[idx]
    
        


def smooth_isolist(isolist, window = 5):
    '''
    Apply a sliding window over sequence and take median

    Window is in sma units
    '''

    if window in [0,1]:
        return isolist

    pa_smooth = []
    eps_smooth = []
    int_smooth = [] 

    for i in range(len(isolist.sma)):
        sma = isolist.sma[i]
        idx = np.where( np.abs(sma - isolist.sma) <= window )[0]

        pa_smooth.append(stats.circmean(isolist.pa[idx]))
        eps_smooth.append(np.mean(isolist.eps[idx]))
        int_smooth.append(np.mean(isolist.intens[idx]))


    smooth_isolist = SmoothenedIsophoteList(isolist.sma,np.array(pa_smooth), np.array([np.nan] * len(isolist.sma)), 
                                            np.array(eps_smooth), np.array([np.nan] * len(isolist.sma)), 
                                            np.array(int_smooth), np.array([np.nan] * len(isolist.sma)))
    
    return smooth_isolist
    




"""
def find_bar_in_isophotes(isolist, sma_min = 6, eps_threshold = 0.25, eps_drop = 0.1, pa_change = 10, pa_variation = 40):
    # First attempt at finding bar in isolists.
    # Curently I have a minimum bar lenght. Maybe I should smooth instead? 
    #Maybe smooth the eps to find eps_max? To avoid weird jumps?
    # TODO: not implemented smooth increase in eps in bar region yet!

    '''
    pa_change and pa_variation in degs. 
    
    '''
    

    
    # Check if there are any elliptical structures
    inds = np.where( (isolist.sma > sma_min) & (isolist.eps > eps_threshold))[0]
    if len(inds) == 0:
        return np.nan, np.nan, np.nan

    # Define temp bar to be at eps_max
    eps_max = np.max(isolist.eps[inds])
    idx = np.where(isolist.eps == eps_max)[0][0]
    
    bar_sma = isolist.sma[idx]
    bar_pa = isolist.pa[idx]
    bar_eps = isolist.eps[idx]

    # Ellipticity drop check
    # We require the ellipticity to drop by at least 0.1 from the bar’s maximum ellipticity in the outer disk
    # So if this has at least one, then it's fine. But maybe I should smooth and check on smoothened? I want to avoid irregular bumps that would trigger this.
    idxs = np.where( ((bar_eps - isolist.eps) > eps_drop) & (bar_sma < isolist.sma))[0]
    if len(idxs) == 0:
        return np.nan, np.nan, np.nan

    # PA change check
    #and the PA to change by at least 10° from the associated bar PA in the outer disk
    idxs = np.where( (np.abs(circdiff(bar_pa, isolist.pa, units = 'rad')) >pa_change/180*np.pi) & (bar_sma < isolist.sma))[0]
    if len(idxs) == 0:
        return np.nan, np.nan, np.nan


    # Implement stable PA check! Check in bar region that there is no giant PA change
    idxs = np.where( (bar_sma > isolist.sma) & (isolist.sma > sma_min) & (np.abs(circdiff(bar_pa, isolist.pa, units = 'rad')) > pa_variation/180*np.pi ))[0]
    if len(idxs) > 0: # Maybe say that max 10% of ellipses in bar region can have this. To avoid one strange ellipse throwing this off
        return np.nan, np.nan, np.nan


    return bar_sma, bar_eps, bar_pa/np.pi*180
"""


def find_bar_in_isophotes(isolist, sma_min = 6, eps_threshold = 0.25, eps_drop = 0.1, eps_max_flex = 0.1, pa_change = 10, pa_variation = 40, plot = False, img = np.array([])):
    # Second attempt at finding bar in isolists.
    # Curently I have a minimum bar length. Maybe I should smooth instead? 
    #Maybe smooth the eps to find eps_max? To avoid weird jumps?
    # TODO: not implemented smooth increase in eps in bar region yet!

    '''
    pa_change and pa_variation in degs. 
    '''


    # Check if there are any elliptical structures
    inds = np.where( (isolist.sma > sma_min) & (isolist.eps > eps_threshold))[0]
    if len(inds) == 0:
        return np.nan, np.nan, np.nan


    eps_max = np.max(isolist.eps[inds])

    possible_bar_end = []
    for i in range(len(isolist.sma)):
        sma_temp = isolist.sma[i]
        pa_temp = isolist.pa[i]
        eps_temp = isolist.eps[i]
        
        # Check if ellipse is elliptical enough
        if not np.abs(eps_temp-eps_max) < eps_max_flex:
            continue



        # Ellipticity drop check
        # We require the ellipticity to drop by at least eps_drop from the bar’s maximum ellipticity in the outer disk
        # So if this has at least one, then it's fine. But maybe I should smooth and check on smoothened? I want to avoid irregular bumps that would trigger this.
        idxs = np.where( ((eps_temp - isolist.eps) > eps_drop) & (sma_temp < isolist.sma))[0]
        if len(idxs) == 0:
            continue

         
    
        # PA change check
        #and the PA to change by at least 10° from the associated bar PA in the outer disk
        idxs = np.where( (np.abs(circdiff(pa_temp, isolist.pa, units = 'rad')) >pa_change/180*np.pi) & (sma_temp < isolist.sma))[0]
        if len(idxs) == 0:
            continue



        # Implement stable PA check! Check in bar region that there is no giant PA change
        idxs = np.where( (sma_temp > isolist.sma) & (isolist.sma > sma_min) & (np.abs(circdiff(pa_temp, isolist.pa, units = 'rad')) > pa_variation/180*np.pi ))[0]
        if len(idxs) > 0: # Maybe say that max 10% of ellipses in bar region can have this. To avoid one strange ellipse throwing this off
            continue


        # If the current sma survives all checkes, it is a possible bar end
        possible_bar_end.append(i)


    # No bars found
    if len(possible_bar_end) == 0:
        return np.nan, np.nan, np.nan


    # Find largest bar-end
    idx = np.max(possible_bar_end)

    bar_sma = isolist.sma[idx]
    bar_pa = isolist.pa[idx]
    bar_eps = isolist.eps[idx]


    if plot:
        fig = plt.figure(figsize=(10, 6))
        outer_gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1], wspace=0.05)
        
        # Left column: the ellispe fits
        left_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer_gs[0], hspace=0.3)
        ax1 = fig.add_subplot(left_gs[0])
        ax2 = fig.add_subplot(left_gs[1])
        ax3 = fig.add_subplot(left_gs[2])


        ax1.errorbar(isolist.sma, isolist.intens, yerr=isolist.int_err, fmt='o', markersize=4)
        ax1.axvline(bar_sma, ls = '--', c = 'k')
        ax1.set_ylabel('Intensity')

        ax2.errorbar(isolist.sma, isolist.eps, yerr=isolist.ellip_err, fmt='o', markersize=4)
        ax2.axvline(bar_sma, ls = '--', c = 'k')
        ax2.set_ylim(0,1)
        ax2.set_ylabel('Ellipticity')

        ax3.errorbar(isolist.sma, isolist.pa/np.pi*180, yerr=isolist.pa_err, fmt='o', markersize=4)
        ax3.axvline(bar_sma, ls = '--', c = 'k')
        ax3.set_ylim(0, 180)
        ax3.set_xlabel('Semimajor Axis Length [pix]')
        ax3.set_ylabel('PA [deg]')


        
        # Right column: the images
        right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer_gs[1], hspace=0.1)
        ax4 = fig.add_subplot(right_gs[0])
        ax5 = fig.add_subplot(right_gs[1])
        
        ax4.set_xticks([])
        ax4.set_yticks([])
        ax5.set_xticks([])
        ax5.set_yticks([])
        
        if img.shape != (0,):
            ax4.imshow(img, origin='lower')    
            ax5.imshow(img, origin='lower')
            
                        
            if ~np.isnan(bar_sma):
                iso = isolist.get_closest(bar_sma)

                # Plot ellipse
                x, y, = iso.sampled_coordinates()
                plt.plot(x, y, color='red')

                # Plot line
                sma = iso.sma
                x0 = iso.x0
                y0 = iso.y0
                pa = iso.pa  # in radians
                dx = sma * np.cos(pa)
                dy = sma * np.sin(pa)
                x_line = [x0 - dx, x0 + dx]
                y_line = [y0 - dy, y0 + dy]
            
                plt.plot(x_line, y_line, color='red', linestyle='-', alpha = 0.5)
            
    
        plt.show()

    return bar_sma, bar_eps, bar_pa/np.pi*180

    

    

def find_disc_in_isophotes(isolist, sma_min = np.nan, buffer = 1.2, plot = False, img =  np.array([])):
    '''
    Find the eps (inclination) and PA of the disc.
    Take mean/median of isophotes outside of bar region. (times a buffer?)

    Take mean of PAs with circmean.

    sma_min can be length of the bar.
    '''
    if np.isnan(sma_min):
        sma_min = 0

    idxs_disc = np.where(isolist.sma > sma_min*buffer)[0]

    disc_eps = np.mean(isolist.eps[idxs_disc])
    disc_pa = stats.circmean(isolist.pa[idxs_disc])

    disc_eps_err = np.std(isolist.eps[idxs_disc])
    disc_pa_err = stats.circstd(isolist.pa[idxs_disc])

    disc_sma = np.mean(isolist.sma[idxs_disc])



    if plot:
        fig = plt.figure(figsize=(10, 6))
        outer_gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1], wspace=0.05)
        
        # Left column: the ellispe fits
        left_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer_gs[0], hspace=0.3)
        ax1 = fig.add_subplot(left_gs[0])
        ax2 = fig.add_subplot(left_gs[1])
        ax3 = fig.add_subplot(left_gs[2])


        ax1.errorbar(isolist.sma, isolist.intens, yerr=isolist.int_err, fmt='o', markersize=4)
        ax1.axvline(sma_min, ls = '--', c = 'k')
        ax1.axvspan(0,sma_min*buffer, color = 'k', alpha = 0.3)
        ax1.set_ylabel('Intensity')

        ax2.errorbar(isolist.sma, isolist.eps, yerr=isolist.ellip_err, fmt='o', markersize=4)
        ax2.axvline(sma_min, ls = '--', c = 'k')
        ax2.axvspan(0,sma_min*buffer, color = 'k', alpha = 0.3)
        ax2.set_ylim(0,1)
        ax2.set_ylabel('Ellipticity')

        ax3.errorbar(isolist.sma, isolist.pa/np.pi*180, yerr=isolist.pa_err, fmt='o', markersize=4)
        ax3.axvline(sma_min, ls = '--', c = 'k')
        ax3.axvspan(0,sma_min*buffer, color = 'k', alpha = 0.3)
        ax3.set_ylim(0, 180)
        ax3.set_xlabel('Semimajor Axis Length [pix]')
        ax3.set_ylabel('PA [deg]')


        
        # Right column: the images
        right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer_gs[1], hspace=0.1)
        ax4 = fig.add_subplot(right_gs[0])
        ax5 = fig.add_subplot(right_gs[1])
        
        ax4.set_xticks([])
        ax4.set_yticks([])
        ax5.set_xticks([])
        ax5.set_yticks([])
        
        if img.shape != (0,):
            ax4.imshow(img, origin='lower')    
            ax5.imshow(img, origin='lower')
            
                        
            if ~np.isnan(sma_min):
                iso = isolist.get_closest(disc_sma)

                # Plot ellipse
                x, y, = iso.sampled_coordinates()
                plt.plot(x, y, color='red')

                # Plot line
                sma = iso.sma
                x0 = iso.x0
                y0 = iso.y0
                pa = iso.pa  # in radians
                dx = sma * np.cos(pa)
                dy = sma * np.sin(pa)
                x_line = [x0 - dx, x0 + dx]
                y_line = [y0 - dy, y0 + dy]
            
                plt.plot(x_line, y_line, color='red', linestyle='-', alpha = 0.5)
            
    
        plt.show()

    
    return disc_eps, disc_pa/np.pi*180



def eps2inc(eps, q0 = np.nan):
    """
    eps_disc can trivially be converted to inc_disc using:

    cos(i) = 1 - eps = b/a      - (1)
    
    where i is the inclination, epsilon is the ellipticity, a is the minor axis, and b is the major axis. However, this assumes a thin disc. Alternatively, one can use: 
    
    cos^2(i) = (q^2 - q_0^2)/(1 - q_0^2)      - (2)
    where q the axis ratio (q = b/a), and q_0 the intrinsic oblateness of the galaxy. Typical values are q_0 approx 0.2 - 0.25.
    
    Here, we use Eq (1) to calculate the inclination. If q0 is defined, we use Eq (2) instead.
    """

    
    if np.isnan(q0):
       return np.arccos(1-eps)/np.pi*180

    else:
        q = 1 - eps
        return np.arccos(np.sqrt((q**2 - q0**2)/(1 - q0**2)))/np.pi*180
        
        
    
def ellipse_grid(img, sma0, n_pa0 = 10, n_eps0 = 10, plot = False):
    '''
    Try a grid of eps0 and pa0, see how bar properties change
    '''

    df = []
    lst_pa0 = np.linspace(0, 180, n_pa0)
    lst_eps0 = np.linspace(0, 1, n_eps0)

    for pa0 in tqdm(lst_pa0):
        for eps0 in lst_eps0:
            try:
                isolist, _ = fit_ellipses(img, sma0 = sma0, eps0 = eps0, pa0 = pa0, verbose = 0)
                bar_sma, bar_eps, bar_pa = find_bar_in_isophotes(isolist)
                new_row = {'pa0' : pa0, 'eps0' : eps0, 'bar_sma' : bar_sma, 'bar_eps' : bar_eps, 'bar_pa' : bar_pa}
            except:
                new_row = {'pa0' : pa0, 'eps0' : eps0, 'bar_sma' : np.nan, 'bar_eps' : np.nan, 'bar_pa' : np.nan}
            df.append(new_row)

    df = pd.DataFrame(df)


    if plot:
        plt.figure(figsize = (15,5))
                
        plt.subplot(1,3,1)
        plt.scatter(df['eps0'],df['pa0'],c=df['bar_sma'])
        plt.colorbar()
        plt.title('bar_sma')
        plt.xlabel('eps0')
        plt.ylabel('pa0')
        
        plt.subplot(1,3,2)
        plt.scatter(df['eps0'],df['pa0'],c=df['bar_eps'], vmin = 0, vmax = 1)
        plt.colorbar()
        plt.title('bar_eps')
        plt.xlabel('eps0')
        plt.ylabel('pa0')
        
        plt.subplot(1,3,3)
        plt.scatter(df['eps0'],df['pa0'],c=df['bar_pa'], vmin = 0, vmax = 180)
        plt.colorbar()
        plt.title('bar_pa')
        plt.xlabel('eps0')
        plt.ylabel('pa0')
        
        plt.tight_layout()
        plt.show()


        
    return df






### ===================== ###
### Fourier Decomposition ###
### ===================== ###


def deproject_galaxy(image, inc, pa_deg, conserve_flux=False):
    """
    Deprojects a galaxy image without clipping the edges by dynamically
    expanding the array sizes during rotation and stretching.
    """
    inc_rad = np.radians(inc)
    
    # Rotate the input array. This aligns the major axis vertically without losing any data.
    rotated_img = rotate(image, pa_deg, reshape=True, order=3, mode='constant', cval=0.0)
    
    # Calculate the horizontal stretch
    stretch_factor = 1.0 / np.cos(inc_rad)
    
    # Stretch only the horizontal axis (axis 1)
    stretched_img = zoom(rotated_img, (1.0, stretch_factor), order=3)
    
    # Rotate back to restore original sky alignment orientation
    final_img = rotate(stretched_img, -pa_deg, reshape=True, order=3, mode='constant', cval=0.0)
    
    # Optional flux conservation
    if conserve_flux:
        final_img *= np.cos(inc_rad)
        
    return final_img





def image_to_polar(image, center=None, num_r=100, num_phi=360, max_r=None):
    """
    Warps a deprojected Cartesian image into polar coordinates (R, Phi).

    IMPORTANT: Phi here is mathematical angles, i.e. counter-clockwise from the positive x-axis. To convert to astro-standard
    East of North (i.e., counter-clockwise from positive y-axis), do: PA_here = 90 - PA_astro. Or PA_here - 90 = PA_astro?
    """
    ny, nx = image.shape
    if center is None:
        cy, cx = ny / 2.0 - 0.5, nx / 2.0 - 0.5
    else:
        cy, cx = center
        
    if max_r is None:
        # Default to the largest circle that fits in the image
        max_r = min(cy, cx, ny - 1 - cy, nx - 1 - cx)
        
    # Create grid of target polar coordinates
    r_vals = np.linspace(0, max_r, num_r)
    phi_vals = np.linspace(0, 2 * np.pi, num_phi, endpoint=False)# - np.pi/2
    
    R, PHI = np.meshgrid(r_vals, phi_vals, indexing='ij')
    
    # Map polar back to Cartesian coordinates for sampling
    y_source = cy + R * np.sin(PHI)
    x_source = cx + R * np.cos(PHI)
    
    # Sample the pixels using cubic interpolation (order=3)
    polar_image = map_coordinates(image, [y_source, x_source], order=3, mode='constant', cval=0.0)
    
    return r_vals, np.degrees(phi_vals), polar_image



def fourier_decompose_polar(r_vals, polar_image, max_m=6):
    """
    Performs 1D Fourier decomposition across each radial bin of a polar image.
    """
    num_r, num_phi = polar_image.shape
    
    # Compute the Real FFT along the azimuthal axis (axis 1)
    # rfft is faster and cleaner since our image data is purely real numbers
    fft_vals = np.fft.rfft(polar_image, axis=1) 
    
    # Normalize by the number of angular bins to keep amplitudes physical
    # The m=0 component requires an extra factor of 0.5 depending on convention,
    # but dividing the full array by num_phi is the standard standard baseline.
    fft_vals = fft_vals / num_phi
    
    # Store results in dictionaries mapped by mode m
    amplitudes = {}
    phases = {}
    
    # m=0 is the axisymmetric component (average profile)
    amplitudes[0] = np.abs(fft_vals[:, 0])
    phases[0] = np.zeros_like(r_vals)
    
    for m in range(1, max_m + 1):
        # In rfft, the index directly corresponds to mode m
        complex_coef = fft_vals[:, m]
        
        # Multiply by 2 because rfft throws away negative frequencies 
        # (conservation of power for real signals)
        amplitudes[m] = 2.0 * np.abs(complex_coef)
        
        # Calculate the phase angle (divided by m to map back to spatial radians)
        phase = np.degrees(np.angle(complex_coef) / m)
        
        phase = (90.0 - phase) % 180.0 #Convert angle from math to astro (EoN) angle.
        
        phases[m] = phase


        
    return amplitudes, phases






def calculate_sky_sigma(image, corner_fraction=0.10, max_iter=5, sigma_thresh=3.0):
    """
    Automatically estimates the background sky noise (sigma) by sampling 
    and sigma-clipping the pixels in the four corners of the image.
    
    Parameters:
    -----------
    image : numpy.ndarray
        The original 2D Cartesian galaxy image.
    corner_fraction : float
        The percentage of the image width/height to slice from each corner.
        Default is 0.10 (10% from each edge).
    max_iter : int
        Number of iterations for the sigma-clipping cleanup loop.
    sigma_thresh : float
        The outlier rejection threshold for the sigma-clipping.
    """
    ny, nx = image.shape
    box_y = int(ny * corner_fraction)
    box_x = int(nx * corner_fraction)
    
    # 1. Extract pixel values from the 4 corners
    top_left     = image[:box_y, :box_x].flatten()
    top_right    = image[:box_y, -box_x:].flatten()
    bottom_left  = image[-box_y:, :box_x].flatten()
    bottom_right = image[-box_y:, -box_x:].flatten()
    
    # Combine all corner pixels into a single background pool
    sky_pixels = np.concatenate([top_left, top_right, bottom_left, bottom_right])
    
    # Remove any NaN or Inf values that might be present from masking
    sky_pixels = sky_pixels[np.isfinite(sky_pixels)]
    
    # 2. Automated Sigma-Clipping Loop
    # This rejects outlier pixels (like stars or cosmic rays) from the sky pool
    for i in range(max_iter):
        if len(sky_pixels) == 0:
            break
        mean = np.mean(sky_pixels)
        std  = np.std(sky_pixels)
        
        # Keep only pixels that are within +/- 3 sigma of the mean
        mask = np.abs(sky_pixels - mean) < (sigma_thresh * std)
        
        # If no more pixels are rejected, the statistic has converged
        if np.all(mask):
            break
            
        sky_pixels = sky_pixels[mask]
        
    # Return the finalized clean standard deviation
    return np.std(sky_pixels)




class fourier_decomposition_config:
    def __init__(self):
        self.resolution_r = 1000
        self.max_r = None
        self.resolution_phi = 1000
        self.plot = True
        self.max_mode = 2


        self.noise_corner_fraction = 0.1
        self.noise_max_iter = 3
        self.noise_sigma_thresh = 3


class fourier_output:
    def __init__(self, r_vals, amps, phi, sky_noise):
        self.r = r_vals
        self.amp = amps
        self.phi = phi

        self.sky_noise = sky_noise

        if 0 in amps.keys():
            self.A0 = self.amp[0]

        if 2 in amps.keys():
            self.A2 = self.amp[2]
            self.phi2 = self.phi[2]

        if 0 in self.amp.keys() and 2 in self.amp.keys():
            self.A2_A0 = self.amp[2]/self.amp[0]




    def plot(self):
        plt.figure(figsize = (10,4))
        plt.subplot(2,2,1)

        plt.plot(self.r, self.amp[0])


        plt.xlabel('Radius')
        plt.ylabel('A0')

        
        plt.subplot(2,2,2)

        plt.plot(self.r, self.amp[2]/self.amp[0])

        
        plt.xlabel('Radius')
        plt.ylabel('A2/A0')
        plt.ylim(0,2)

        
        plt.subplot(2,2,3)

        plt.plot(self.r, self.amp[2])
        plt.xlabel('Radius')
        plt.ylabel('A2')



        plt.subplot(2,2,4)

        plt.plot(self.r, self.phi[2])
        plt.xlabel('Radius')
        plt.ylabel('Phi2')




        plt.tight_layout()
        plt.show()

        



        

def fourier_decomposition(img, inc = None, pa_disc = None, center = None, config = None):
    """
    DESCRIPTION:
    
    This function will use Fourier-techiniques to calculate XYZ.
    
    
    It is a multi-step process:
    1 - Deproject the image using the inclination and PA of the major axis. This is only done is inc and pa_disc values are used as input
    2 - Then, transform from cartesian coordinates to polar coordinates. Fourier decomposition evaluates the azimuthal variations 
    (changes in brightness as you go around in a circle) at distinct radial distances from the galaxy's center. 
    Doing this directly on a square pixel grid is computationally messy, so converting the image to a polar grid 
    simplifies the Fourier math into a straightforward 1D Fast Fourier Transform (FFT) for each radius.
    3 - Do the FFT.

    """
    
    if config == None:
        config = fourier_decomposition_config()



    ### Step 1: deproject image 
    if inc is not None and pa_disc is not None:
        deprojected_image = deproject_galaxy(img, inc, pa_disc, conserve_flux = False)
    else:
        deprojected_image = img




    ### Step 2: 
    r_vals, phi_vals, polar_image = image_to_polar(deprojected_image, center=center, num_r=config.resolution_r, num_phi = config.resolution_phi, max_r = config.max_r)



    ### Step 3:
    amps, phases = fourier_decompose_polar(r_vals, polar_image, max_m=config.max_mode)



    
    ### Step 4: Calcualte sky sigma, not really needed now but will be needed later to extract bar properties
    sky_noise = calculate_sky_sigma(img, corner_fraction=config.noise_corner_fraction, max_iter=config.noise_max_iter, sigma_thresh=config.noise_sigma_thresh)



    results = fourier_output(r_vals, amps, phases, sky_noise)



    if config.plot:

        nfigs = 3
        if inc is None and pa_disc is None:
            nfigs = 2
        i_fig = 1

        plt.figure(figsize = (nfigs * 3,3))

        plt.subplot(1,nfigs,i_fig)
        plt.imshow(np.log10(img), origin='lower', norm='asinh')
        plt.title('Input Image')
        #plt.colorbar()
        i_fig+=1


        if inc is not None and pa_disc is not None:
            plt.subplot(1,nfigs,i_fig)
            plt.imshow(np.log10(deprojected_image), origin='lower', norm='asinh')
            plt.title('Deprojected Image')
            i_fig+=1


        plt.subplot(1,nfigs,i_fig)
        plt.imshow(np.log10(polar_image), origin='lower', norm='asinh', extent = [phi_vals[0], phi_vals[-1], r_vals[0], r_vals[-1]], aspect='auto')
        plt.title('Polar Projection')
        i_fig+=1


        
        plt.tight_layout()
        plt.show()


    return results




def find_bar_in_fourier_decomposition(fourier_output, A2_normalized_threshold = 0.2, delta_phi_threshold = 15, sky_noise = None, plot = False):
    """
    Automates bar parameter extraction using raw I2 peak anchoring,
    sky_noise noise truncation, and phase drift tracking.
    
    Parameters:
    -----------

    fourier_output: A fourier_output object, which is the output of fourier_decomposition(image)
    sky_noise : float
        The background noise standard deviation from the original image.
    """

    r_vals = fourier_output.r
    
    A0 = fourier_output.amp[0]
    A2 = fourier_output.amp[2]
    A2_normalized = A2/A0
    phi2 = fourier_output.phi[2]

    if sky_noise is None:
       sky_noise = fourier_output.sky_noise

    
    # Double Safeguard: Truncate arrays where the galaxy signal hits the noise floor
    # This prevents the outward phase loop from ever stepping into the chaotic sky background.
    
    idx_edge_galaxy = np.where(A0 < 5.0 * sky_noise)[0]
    if len(idx_edge_galaxy) > 0:
        idx_edge_galaxy = idx_edge_galaxy[0]
    else:
        idx_edge_galaxy = -1
        
    
    # Fallback to prevent crashing if the thresholding is too aggressive on a faint object
    if np.sum(idx_edge_galaxy) < 5:
        idx_edge_galaxy = -1
        
    r_gal = r_vals[:idx_edge_galaxy]
    A0_gal = A0[:idx_edge_galaxy]
    A2_gal = A2[:idx_edge_galaxy]
    A2_norm_gal = A2_normalized[:idx_edge_galaxy]
    phi2_gal = phi2[:idx_edge_galaxy]

    # Find where the raw I2 profile peaks inside the valid galaxy data
    raw_peak_idx = np.argmax(A2_gal)
    r_at_peak = r_gal[raw_peak_idx]
    
    # Bar Check: If normalized amplitude at this structural peak is <= 0.2, it's unbarred
    if A2_norm_gal[raw_peak_idx] <= A2_normalized_threshold:
        return np.nan, np.nan, np.nan
        
        # return {
        #     'is_barred': False,
        #     'bar_strength_Q2': 0.0,
        #     'bar_length_pixels': 0.0,
        #     'bar_pa_astro_deg': 0.0
        # }
    
    # Establish the reference phase at this stable anchor point
    ref_math_pa = phi2_gal[raw_peak_idx]
    
    # Move outwards from the raw peak radius to track phase drift
    outward_indices = np.where(r_gal > r_at_peak)[0]
    r_bar = r_gal[-1]  # Default fallback to the edge of the detectable galaxy

    found_bar_end = False
    for idx in outward_indices:
        # Calculate angular distance accounting for the -90 to +90 wrapping
        phase_drift = np.abs(phi2_gal[idx] - ref_math_pa)
        phase_drift = np.minimum(phase_drift, 180.0 - phase_drift)
        
        # Stop the moment the phase profile twists by more than 15 degrees
        if phase_drift > delta_phi_threshold:
            r_bar = r_gal[idx]
            found_bar_end = True
            break

    if found_bar_end == False:
        return np.nan, np.nan, np.nan
        
            
    # Isolate the region belonging strictly to the verified bar bounds
    bar_mask = (r_gal <= r_bar)
    
    # Extract quantitative parameters within the clean bar region
    Q2 = np.max(A2_norm_gal[bar_mask])
    median_math_pa = np.median(phi2_gal[bar_mask])
    
    # Convert the final stable math phase back to Astronomical PA (North through East)
    #astro_bar_pa = (90.0 - median_math_pa) % 180.0







    if plot: 
        plt.figure(figsize = (10,6))
        plt.subplot(2,2,1)

        plt.plot(fourier_output.r, fourier_output.amp[0])

        plt.axvline(r_gal[-1], ls = '--', c = 'k', label = '5*sky_noise')
        plt.axvline(r_bar, ls = '--', c = 'C1', label = 'Bar Radius')

        
        plt.xlabel('Radius')
        plt.ylabel('A0')
        plt.legend()

        
        plt.subplot(2,2,2)

        plt.plot(fourier_output.r, fourier_output.amp[2]/fourier_output.amp[0])

        
        plt.axvline(r_gal[-1], ls = '--', c = 'k', label = '5*sky_noise')
        plt.axvline(r_bar, ls = '--', c = 'C1', label = 'Bar Radius')

        
        plt.xlabel('Radius')
        plt.ylabel('A2/A0')
        plt.ylim(0,2)

        
        plt.subplot(2,2,3)

        plt.plot(fourier_output.r, fourier_output.amp[2])

        plt.axvline(r_gal[-1], ls = '--', c = 'k', label = '5*sky_noise')
        plt.axvline(r_bar, ls = '--', c = 'C1', label = 'Bar Radius')
        
        plt.xlabel('Radius')
        plt.ylabel('A2')



        plt.subplot(2,2,4)

        plt.plot(fourier_output.r, fourier_output.phi[2])

        plt.axvline(r_gal[-1], ls = '--', c = 'k', label = '5*sky_noise')
        plt.axvline(r_bar, ls = '--', c = 'C1', label = 'Bar Radius')

        
        plt.xlabel('Radius')
        plt.ylabel('Phi2')




        plt.tight_layout()
        plt.show()


    

    return r_bar, Q2, median_math_pa
    
    # return {
    #     'is_barred': True,
    #     'bar_strength_Q2': Q2,
    #     'bar_length_pixels': r_bar,
    #     'bar_pa_astro_deg': astro_bar_pa
    # }
    