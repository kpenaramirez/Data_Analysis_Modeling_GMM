import numpy as np
import pylab as pl
from scipy.signal import medfilt2d
from scipy.ndimage import gaussian_filter
import pickle as pk
from scipy.optimize import minimize
from os import listdir
#


def gauss_2d(theta, x, y):
    #
    sx, mux, sy, muy, corr, peak, bg = theta
    #
    g_prob = peak *\
        np.exp(
            - (0.5 / (1 - corr ** 2))*(
                ((x - mux) / sx) ** 2 +
                ((y - muy) / sy) ** 2 -
                2*corr*(x-mux)*(y-muy)/(sx*sy)
            )
        ) + bg
    #
    return g_prob
#


def gauss_prob(theta, x, y):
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
#


def chisq(theta, pra, pde, im, im_err):

    #

    if theta[0] <= 0:
        return np.inf
    if theta[2] <= 0:
        return np.inf

    cq = (
        (im - gauss_2d(theta, pra, pde)) / im_err
    ) ** 2

    t = ''
    for ss in theta:
        if np.abs(ss) < 1e-3:
            t += '{0:.3e} '.format(ss)
        else:
            t += '{0:.3f} '.format(ss)
    print(t+' {0:.5f}'.format(cq.sum()))
    #
    return cq.sum()


def mad(x):
    return np.median(np.abs(x-np.median(x)))


#
pks = []
for t in listdir('./'):
    if t.find('pk') > -1:
        pks.append(t)
#
fil_cat = open('ListGAIAandVVV_20191111.csv', 'r')
ra_cen = []
dec_cen = []
rad = []
name = []
for t in fil_cat.readlines():
    if t.find('NAME') > -1:
        continue
    temp = t.split(',')
    ra_cen.append(float(temp[3]))
    dec_cen.append(float(temp[4]))
    rad.append(float(temp[8]))
    name.append(temp[0])
#
file_out = open('pm_peak_fit.dat', 'w')
for i in range(len(name)):
    this_p = name[i]+'_combi.pk'
    try:
        temp = open(this_p, 'rb')
        p = pk.load(temp)
        temp.close()
    except:
        continue

    temp = open(this_p, 'rb')
    p = pk.load(temp)
    temp.close()

    ra_c, de_c = ra_cen[i], dec_cen[i]
    r_c = np.clip(rad[i], 0.1, 1.0)
    #
    r = np.sqrt(((p['ra'] - ra_c) * np.cos(de_c * np.pi / 180.))
                ** 2+(p['dec']-de_c)**2)
    pr = p['pmra']*np.cos(de_c*np.pi/180.)
    epr = p['epmra']*np.cos(de_c*np.pi/180.)
    pd = p['pmdec']
    epd = p['epmdec']

    res_all = []
    #
    for iter in range(100):

        pr_t = pr + \
            np.random.normal(0, 1, len(pr)) * epr
        pd_t = pd + \
            np.random.normal(0, 1, len(pd)) * epd

        ii_in = np.where(
            (r < r_c) &
            (p['mj'] > 0) &
            (p['mj'] < 17) &
            (p['mk'] < 16) &
            (p['plx'] < 5) &
            (p['plx'] >= 0.0) &
            (np.abs(pr_t) < 15) &
            (np.abs(pd_t) < 15)
        )[0]

        ii_out = np.where(
            (r > r_c) &
            (r < r_c*np.sqrt(2)) &
            (p['mj'] > 0) &
            (p['mj'] < 17) &
            (p['mk'] < 16) &
            (p['plx'] < 5) &
            (p['plx'] >= 0.0) &
            (np.abs(pr_t) < 15) &
            (np.abs(pd_t) < 15)
        )[0]

        bin_d = 0.8*2*(np.percentile(pd[ii_in], 75) -
                       np.percentile(pd[ii_in], 25))/len(ii_in)**(1/3.)
        bin_r = 0.8*2*(np.percentile(pr[ii_in], 75) -
                       np.percentile(pr[ii_in], 25)) / len(ii_in)**(1 / 3.)

        nbins = int(np.max([40./bin_d, 40./bin_r]))

        im, x, y = np.histogram2d(
            pr_t[ii_in], pd_t[ii_in], range=[[-15, 15], [-15, 15]],
            bins=nbins,
        )

        im2, x2, y2 = np.histogram2d(
            pr_t[ii_out], pd_t[ii_out], range=[[-15, 15], [-15, 15]],
            bins=nbins,
        )
        dif = im - im2
        dif_err = np.sqrt(im+im2)
        dif_filt = gaussian_filter(dif, 0.5/bin_d)

        pr_ax = x[0:-1]+0.5*(x[1]-x[0])
        pd_ax = y[0:-1]+0.5*(y[1]-y[0])

        m = np.where(dif_filt == dif_filt.max())

        peak = [pr_ax[m[0]], pd_ax[m[1]]]

        x2d = np.array([[t]*len(pd_ax) for t in pr_ax])
        y2d = np.array([pd_ax for t in pr_ax])

        im_to_fit = dif[
            m[0][0] - int(2. / bin_r): m[0][0] + int(2. / bin_r),
            m[1][0] - int(2. / bin_d): m[1][0] + int(2. / bin_d)
        ]
        err_to_fit = dif_err[
            m[0][0] - int(2. / bin_r): m[0][0] + int(2. / bin_r),
            m[1][0] - int(2. / bin_d): m[1][0] + int(2. / bin_d)
        ].clip(1, 1e7)
        x_to_fit = x2d[
            m[0][0] - int(2. / bin_r): m[0][0] + int(2. / bin_r),
            m[1][0] - int(2. / bin_d): m[1][0] + int(2. / bin_d)
        ]
        y_to_fit = y2d[
            m[0][0] - int(2. / bin_r): m[0][0] + int(2. / bin_r),
            m[1][0] - int(2. / bin_d): m[1][0] + int(2. / bin_d)
        ]

        cof0 = [
            0.5, np.median(x_to_fit),
            0.5, np.median(y_to_fit),
            0.0, im_to_fit.max(), 0.0
        ]

        result = minimize(chisq, cof0,
                          args=(x_to_fit, y_to_fit, im_to_fit, err_to_fit),
                          method='Powell'
                          )

        res_all.append(result['x'])
    res_all = np.array(res_all)
    temp = ''
    for t in range(res_all.shape[1]):
        t1 = np.median(res_all[:, t])
        t2 = 1.48*mad(res_all[:, t])
        temp += '{0:.7f}\t{1:.7f}\t'.format(t1, t2)
    file_out.write(name[i]+'\t'+temp[0:-1]+'\n')
file_out.close()
