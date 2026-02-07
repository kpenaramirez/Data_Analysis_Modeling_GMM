import pdb
import corner
import scipy.optimize as op
import numpy as np
import emcee as mc
import pylab as pl
from matplotlib.backends.backend_pdf import PdfPages
import pickle as pk
import multiprocessing as mp
#


def MAD(x):
    return np.median(np.abs(x-np.median(x)))


def king(theta, r):
    # "apodized" king profile, includes background
    rc, rt, s0, sb = theta
    out = sb+(1.0-1.0/(1.0+np.exp(-5.0*(r-rt)))) *\
        s0*((1.0+(r/rc)**2.0)**(-0.5)-(1.0+(rt/rc)**2.0)**(-0.5))**2.0
    # out=sb+(r<=rt)*\
    #     s0*((1.0+(r/rc)**2.0)**(-0.5)-(1.0+(rt/rc)**2.0)**(-0.5))**2.0
    #
    return out
#


def sigmoid(r, rt):
    return (1.0-1.0/(1.0+np.exp(-5.0*(r-rt))))
#


def king_nobg(theta, r):
    rc, rt, s0 = theta
    out = (1.0-1.0/(1.0+np.exp(-5.0*(r-rt)))) *\
        s0*((1.0+(r/rc)**2.0)**(-0.5)-(1.0+(rt/rc)**2.0)**(-0.5))**2.0
    #
    return out
#


def king_surf_integral(theta, r, dr):
    # Integrating king profile
    # http://adsabs.harvard.edu/abs/2008A%26A...477..165P
    rc, rt, s0, sb = theta
    #
    def fdr(x): return (1+(x/rc)**2)**(0.5)
    #

    def int_k(x): return s0*rc**2*np.pi*(
        np.log(fdr(x)**2)-4*(fdr(x)-1)/fdr(rt)+(x/rc)**2/(fdr(rt)**2)
    )
    def int_bg(x): return np.pi*sb*x**2
    #
    # King density only to rt
    #
    result = (int_k(r+dr)*(r+dr <= rt)+int_k(rt)*(r+dr > rt)-int_k(r))*(r < rt) +\
        int_bg(r+dr)-int_bg(r)
    # result=int_k(r+dr)-int_k(r) #+int_bg(r+dr)-int_bg(r)
    #
    return result
#


def king_nobg_surf_integral(theta, r, dr):
    # Integrating king profile
    # http://adsabs.harvard.edu/abs/2008A%26A...477..165P
    rc, rt, s0 = theta
    #
    def fdr(x): return (1+(x/rc)**2)**(0.5)
    #

    def int_k(x): return s0*rc**2*np.pi*(
        np.log(fdr(x)**2)-4*(fdr(x)-1)/fdr(rt)+(x/rc)**2/(fdr(rt)**2)
    )
    #
    # King density only to rt
    #
    result = (int_k(r+dr)*(r+dr <= rt)+int_k(rt)*(r+dr > rt)-int_k(r))*(r < rt)
    #
    return result
#


def loglike(theta, x, y, r_max):
    rc, rt, f, xc, yc = theta
    if np.isnan(theta).any():
        return -np.inf
    # some hard limits
    # If I don't put his here, the optimization bit craps out
    if rc <= 0.01:
        return -np.inf
    if rc > r_max:
        return -np.inf
    if rt <= 0.01:
        return -np.inf
    if rt > r_max:
        return -np.inf
    if f <= 0:
        return -np.inf
    if f > 1:
        return -np.inf
    if rc > rt:
        return -np.inf
    # This avoids normalization problems
    if np.sqrt(xc**2+yc**2)+rt**2 > r_max**2:
        return -np.inf
    #
    r = np.sqrt((x-xc)**2+(y-yc)**2)
    dn = king_nobg([rc, rt, 1.0], r)
    norm = king_nobg_surf_integral([rc, rt, 1.0], 0, rt)
    s = np.pi*r_max**2
    #
    loglike = np.sum(np.log(f*dn/norm+(1-f)*(1./s)))
    #
    return loglike
#


def logprior(theta, r_max):
    rc, rt, f, xc, yc = theta
    # some hard limits
    if rc <= 0:
        return -np.inf
    if rc > r_max:
        return -np.inf
    if rt <= 0:
        return -np.inf
    if rt > r_max:
        return -np.inf
    if f <= 0:
        return -np.inf
    if f > 1:
        return -np.inf
    if rc > rt:
        return -np.inf
    # jeffreys priors all around
    logpri = -np.log(rc)
    logpri += -np.log(rt)
    # f is an uniform prior
    # these are normal(0,2.)
    logpri += -0.5*(xc/2.)**2-np.log(2*np.sqrt(2*np.pi))
    logpri += -0.5*(yc/2.)**2-np.log(2*np.sqrt(2*np.pi))
    #
    return logpri
#


def logprob(theta, x, y, r_max):
    lp = logprior(theta, r_max)
    if not np.isfinite(lp):
        return - np.inf
    ll = loglike(theta, x, y, r_max)
    t = ''
    for ss in theta:
        if np.abs(ss) < 1e-3:
            t += '{0:+.3e} '.format(ss)
        else:
            t += '{0:+.3f} '.format(ss)
    print(t+' {0:.5f}'.format(lp + ll))
    return lp + ll


def gauss_2d(theta, x, y):
    #
    sx, mux, sy, muy, corr = theta
    #
    g_prob = 1./(2*np.pi*sx*sy*np.sqrt(1-corr**2)) *\
        np.exp(
            - (0.5 / (1 - corr ** 2))*(
                ((x - mux) / sx) ** 2 +
                ((y - muy) / sy) ** 2 -
                2*corr*(x-mux)*(y-muy)/(sx*sy)
            )
    )
    #
    return g_prob


def mp_pdf(theta, pr, pd, epr, epd, x, y):
    #
    return gauss_2d(theta, x, y) *\
        gauss_2d([epr, pr, epd, pd, 0.0], x, y)


def int_pdf(theta, pr, pd, epr, epd, i):

    xr = np.random.uniform(-1, 1, 1000) * 5 * epr
    xd = np.random.uniform(-1, 1, 1000) * 5 * epd

    return np.sum(
        mp_pdf(theta, pr, pd, epr, epd, xr, xd)
    )*4.0/1000., i


if __name__ == '__main__':

    #
    ###############################################################################
    ###############################################################################
    ###############################################################################
    #
    fil_cat = open('ListGAIAandVVV_20191111.csv', 'r')
    name = []
    for this_line in fil_cat.readlines():
        temp = this_line.split(',')
        name.append(temp[0])
    fil_cat.close()
    for raiz in name:
        try:
            temp = open(raiz+'_combi.pk', 'rb')
            cp = pk.load(temp)
            temp.close()
        except:
            continue

        temp = open('pm_peak_fit.dat', 'r')
        for this_line in temp.readlines():
            if this_line.find(raiz) > -1:
                print(this_line)
                tt = this_line.split('\t')
                theta_temp = np.array([
                    float(t) for t in tt[1:-2]
                ])
        temp.close()

        theta = [theta_temp[0], theta_temp[2], theta_temp[4],
                 theta_temp[6], theta_temp[8]]

        fil_cat = open('ListGAIAandVVV_20191111.csv', 'r')
        for this_line in fil_cat.readlines():
            if this_line.find(raiz) > -1:
                print(this_line)
                temp = this_line.split(',')
                ra_c = float(temp[3])
                de_c = float(temp[4])
                rad = float(temp[8])
        fil_cat.close()

        ra = cp['ra']
        dec = cp['dec']
        mj = cp['mj'].astype(float)
        mk = cp['mk']
        pra = cp['pmra'].astype(float)*np.cos(de_c*np.pi/180.)
        epra = cp['epmra'].astype(float)*np.cos(de_c*np.pi/180.)
        pra[pra == None] = 999.
        pde = cp['pmdec'].astype(float)
        epde = cp['epmdec'].astype(float)
        pde[pde == None] = 999.

        x = ((ra-ra_c)*np.cos(de_c*np.pi/180.))*60.
        y = (dec-de_c)*60.
        r0 = np.sqrt(x ** 2 + y ** 2)

        r_max = np.clip(5.*rad*60., 0.2*60., 0.9*r0.max())

        p3 = gauss_2d(theta, pra, pde)
        pi = p3/p3.max()
        ind = np.where(
            (pi > 1e-3) &
            (cp['plx'] < 5.) &
            (cp['plx'] > 0.) &
            (r0 < r_max) &
            (np.abs(pra) < 30) &
            (np.abs(pde) < 30)
        )[0]
        #
        nll = lambda *args: -loglike(*args)
        result = op.minimize(nll, [0.5*rad*60., r_max, 0.1, 2, 1],
                             args=(x[ind], y[ind], r_max))
        #
        # EMCEE
        #
        ndim, nwalkers = 5, 100
        pos = [result["x"] + result["x"]*1e-1*np.random.randn(ndim)
               for i in range(nwalkers)]
        #
        sampler = mc.EnsembleSampler(nwalkers, ndim, logprob,
                                     args=(x[ind], y[ind], r_max))
        sampler.run_mcmc(pos, 1000)
        #
        samples = sampler.chain[:, 100:, :].reshape((-1, ndim))
        rcm = np.median(samples[:, 0])
        rtm = np.median(samples[:, 1])
        fm = np.median(samples[:, 2])
        xcm = np.median(samples[:, 3])
        ycm = np.median(samples[:, 4])
        sbm = float(len(ind))*(1-fm)/(np.pi*r_max**2)
        n_cl = float(len(ind))*fm
        n_s = king_nobg_surf_integral([rcm, rtm, 1.], 0, rtm)
        s0m = n_cl/n_s
        #
        fig = corner.corner(samples, labels=["rc", "rt", "f", "xc", "yc"])
        fig.savefig(raiz+"_post.pdf")
        #
        pdf = PdfPages(raiz+'.pdf')
        pl.clf()
        r = np.sqrt((x[ind]-xcm)**2+(y[ind]-ycm)**2)
        n, r_e = np.histogram(r, range=[0, r_max], bins=60)
        rb = r_e[0:-1]
        s = np.pi*((r_e[1]-r_e[0])**2+2*rb*(r_e[1]-r_e[0]))
        err = np.sqrt(n)/s
        pl.plot(rb, n/s, 'bo')
        pl.errorbar(rb, n/s, yerr=err, fmt='.')
        rs = rb.max()*np.arange(1000)/999.
        ds = rs[1]-rs[0]
        pl.plot(rs, king_surf_integral(
            [rcm, rtm, s0m, sbm], rs, ds)/(np.pi*(ds**2+2*ds*rs)), 'r')
        pl.xlabel('r (arcmin)')
        pl.ylabel('stars/arcmin^2')
        pl.axvline(rcm, color='r', ls='--')
        pl.axvline(rtm, color='r', ls='--')
        pl.axhline(sbm, color='k', ls='--')
        pl.title('rc={0:.3f} rt={1:.3f}'.format(rcm, rtm))
        pl.xlim(0, r_max)
        pdf.savefig()
        #
        pl.clf()
        md = MAD((mj-mk)[ind])
        pl.scatter(
            (ra[ind] - ra_c)*np.cos(de_c*np.pi / 180.),
            dec[ind]-de_c,
            s=(0.5*(20 - mj[ind].clip(10, 20))) ** 2,
            c=(mj[ind] - mk[ind]).
            clip(np.median(mj[ind] - mk[ind]) -
                 3*md, np.median(mj[ind] - mk[ind]) + 3*md),
            alpha=0.75, lw=0
        )
        xs = np.pi*np.arange(1000)/999.
        pl.plot((xcm+rcm*np.cos(xs))/60., (ycm+rcm*np.sin(xs))/60., 'k-')
        pl.plot((xcm+rcm*np.cos(xs))/60., (ycm-rcm*np.sin(xs))/60., 'k-')
        rr = rtm
        pl.plot((xcm+rr*np.cos(xs))/60., (ycm+rr*np.sin(xs))/60., 'k-.')
        pl.plot((xcm+rr*np.cos(xs))/60., (ycm-rr*np.sin(xs))/60., 'k-.')
        pl.xlim(-(5+rr)/60., (5+rr)/60.)
        pl.ylim(-(5+rr)/60., (5+rr)/60.)
        pl.axhline(ycm/60.)
        pl.axvline(xcm/60.)
        pl.xlabel('RA-RA0')
        pl.ylabel('Dec-Dec0')
        pdf.savefig()
        pl.clf()
        r = np.sqrt((x-xcm)**2+(y-ycm)**2)
        ind = np.where(
            (pi > 1e-3) &
            (cp['plx'] < 5.) &
            (cp['plx'] > 0.) &
            (r < rtm) &
            (np.abs(pra) < 30) &
            (np.abs(pde) < 30)
        )[0]
        pl.scatter(
            (mj - mk)[ind], mk[ind],
            s=(rtm/r[ind]).clip(1, 20), c=pi[ind], alpha=0.8
        )
        pl.colorbar()
        pl.xlim(-1, 5)
        pl.ylim(17, 6)
        pdf.savefig()
        pdf.close()
        #
        for i in range(samples.shape[1]):
            m = np.median(samples[:, i])
            print(m, m-np.percentile(samples[:, i], 5),
                  np.percentile(samples[:, i], 95)-m)
        temp = open(raiz + '_king.pk', 'wb')
        pk.dump(samples, temp)
        temp.close()

        pl.close('all')
