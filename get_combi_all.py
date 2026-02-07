from scipy.spatial import KDTree
import numpy as np
import pickle as pk
import psycopg2 as pg2
from psycopg2 import extras
import multiprocessing as mp
import os
from subprocess import call
#


def get_vvv(ra, dec, rad):
    #
    #
    # Defining query string
    #
    #
    query_str = 'SELECT sourceid,ra,dec,l,b,pmra,pmdec, '
    query_str += 'epmra,epmdec,plx,eplx,zmag,ezmag,ymag,eymag,  '
    query_str += 'jmag,ejmag,hmag,ehmag,kmag,ekmag  '
    query_str += 'FROM leigh_smith.virac_pm2 WHERE  '
    query_str += "(jmag>0 OR hmag>0) AND kmag>0 "
    query_str += "AND kepochs>30 AND "
    query_str += "q3c_radial_query("
    query_str += "ra, dec, {0:.9f}, {1:.9f}, {2:.3f});".format(ra, dec, rad)
    # #
    #
    #
    conn = pg2.connect(host="cappc127.ast.cam.ac.uk", user="cgonzal",
                       database="wsdb",
                       password="M4T4dero,numero5")
    cur = conn.cursor(cursor_factory=extras.DictCursor)
    cur.execute(query_str)
    results = cur.fetchall()
    #
    #
    #
    rel_key = [t[0] for t in cur.description]
    short_result = {}
    for this_key in rel_key:
        temp = []
        for i in range(len(results)):
            temp.append(results[i][this_key])
        short_result[this_key] = np.array(temp)
    #
    cur.close()
    conn.close()
    #
    return short_result


def get_2mass(ra, dec, rad):
    query_str = \
        """
            SELECT ra,dec,pmra,pmra_error,pmdec,pmdec_error,
            parallax, parallax_error, phot_bp_mean_mag,
            phot_rp_mean_mag, phot_g_mean_mag, j_m, j_msigcom,
            h_m, h_msigcom, k_m, k_msigcom
            FROM gaia_dr2_aux.gaia_source_2mass_xm WHERE
            q3c_radial_query(ra, dec, {0:.9f}, {1:.9f}, {2:.3f});
        """.format(ra, dec, rad)
    #
    conn = pg2.connect(host="cappc127.ast.cam.ac.uk", user="cgonzal",
                       database="wsdb",
                       password="M4T4dero,numero5")
    cur = conn.cursor(cursor_factory=extras.DictCursor)
    cur.execute(query_str)
    results = cur.fetchall()
    #
    #
    #
    rel_key = [t[0] for t in cur.description]
    short_result = {}
    for this_key in rel_key:
        temp = []
        for i in range(len(results)):
            temp.append(results[i][this_key])
        short_result[this_key] = np.array(temp)
    #
    cur.close()
    conn.close()
    #
    return short_result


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


def pairmag(m1, e1, m2, e2):
    if e2 == None:
        e2 = 999.
    if e1 == None:
        e1 = 999.
    if m2 == None:
        m2 = 999.
    if m1 == None:
        m1 = 999.
    if (np.isnan(m1) | (m1 == 999)) & (np.isnan(m2) | (m2 == 999)):
        return - 99.99, 999.
    elif (np.isnan(m1) | (m1 == 999)):
        return m2, e2
    elif (np.isnan(m2) | (m2 == 999)):
        return m1, e1
    else:
        t = (m1 / e1**2 + m2 / e2**2) / (1./e1**2+1./e2**2)
        et = (1. / e1 + 1. / e2) / (1./e1**2+1./e2**2)
        return t, et


def pairmag_vec(m1, e1, m2, e2):

    e2[e2 == None] = 999.
    e1[e1 == None] = 999.
    e2[m2 == None] = 999.
    e1[m1 == None] = 999.
    m1[m1 == None] = 999.
    m2[m2 == None] = 999.

    res = np.zeros(len(m1)) + 999.

    w1 = (1. / e1 ** 2) * (e1 != 999.)
    w2 = (1. / e2 ** 2) * (e2 != 999.)

    # to avoid zero division
    all_ones = np.ones_like(w1)

    t = (m1 * w1 + m2 * w2) / (w1 + w2 + all_ones*(w1+w2 == 0))
    t[w1+w2 == 0] = 999.
    et = (1. / e1 + 1. / e2) / (w1 + w2 + all_ones*(w1+w2 == 0))
    et[w1 + w2 == 0] = 999.

    source = all_ones*(w1 > 0)+all_ones*10*(w2 > 0)

    return t, et, source

#


def get_combi(ra, dec, rad, name):

    print('Querying for ' + name + ' with radius {0:.2f}'.format(rad))
    # small query to see if center in DB
    p = get_vvv(ra, dec, 0.05)
    if len(p['ra']) == 0:
        print(name + ' not in VIRAC')
        return 0.0

    p = get_vvv(ra, dec, rad)

    print('Found {0:d} entries in VIRAC'.format(len(p['ra'])))
    p2m = get_2mass(ra, dec, rad)
    print('Found {0:d} entries in Gaia_2MASS'.format(len(p2m['ra'])))

    dg = np.vstack((p2m['ra'], p2m['dec'])).T
    dv = np.vstack((p['ra'], p['dec'])).T

    tree = KDTree(dg)
    dg, ig = tree.query(dv)
    r = np.sqrt(
        ((p['ra'] - p2m['ra'][ig])*np.cos(np.pi*p['dec'] / 180.))**2 +
        (p['dec']-p2m['dec'][ig])**2
    ) * 3600.
    print('Tree done for' + name)

    cp = {
        'ra': np.array([]),
        'dec': np.array([]),
        'mz': np.array([]),
        'ez': np.array([]),
        'my': np.array([]),
        'ey': np.array([]),
        'mj': np.array([]),
        'ej': np.array([]),
        'mh': np.array([]),
        'eh': np.array([]),
        'mk': np.array([]),
        'ek': np.array([]),
        'pmra': np.array([]),
        'epmra': np.array([]),
        'pmdec': np.array([]),
        'epmdec': np.array([]),
        'plx': np.array([]),
        'eplx': np.array([]),
        'src': np.array([]),
    }

    j2v = p2m['j_m'].astype(float) -\
        0.031 * (p2m['j_m'].astype(float) - p2m['k_m'].astype(float))
    ej2v = np.sqrt(
        1.031*p2m['j_msigcom'].astype(float)**2 +
        0.031 * p2m['k_msigcom'].astype(float)**2
    )
    h2v = p2m['h_m'].astype(float) +\
        0.015 * (p2m['j_m'].astype(float) - p2m['k_m'].astype(float))
    eh2v = np.sqrt(
        1.015*p2m['h_msigcom'].astype(float)**2 +
        0.015 * p2m['k_msigcom'].astype(float)**2 +
        0.015 * p2m['j_msigcom'].astype(float)**2
    )
    k2v = p2m['k_m'].astype(float) -\
        0.006 * (p2m['j_m'].astype(float) - p2m['k_m'].astype(float))
    ek2v = np.sqrt(
        1.006*p2m['k_msigcom'].astype(float)**2 +
        0.006 * p2m['j_msigcom'].astype(float)**2
    )

    # introducing forced 2MASS completeness
    ej2v[j2v > 15] = 999.
    j2v[j2v > 15] = 999.
    eh2v[h2v > 14] = 999.
    h2v[h2v > 14] = 999.
    ek2v[k2v > 13.5] = 999.
    k2v[k2v > 13.5] = 999.

    done2 = np.zeros(len(p2m['ra']))
    donev = np.zeros(len(p['ra']))

    i = np.where(r < 0.3)[0]

    if len(i) > 0:
        cp['ra'] = np.append(cp['ra'], p2m['ra'][ig[i]])
        cp['dec'] = np.append(cp['dec'], p2m['dec'][ig[i]])
        cp['mz'] = np.append(cp['mz'], p['zmag'][ig[i]])
        cp['ez'] = np.append(cp['ez'], p['ezmag'][ig[i]])
        cp['my'] = np.append(cp['my'], p['ymag'][ig[i]])
        cp['ey'] = np.append(cp['ey'], p['eymag'][ig[i]])
        t, et, s = pairmag_vec(
            j2v[ig[i]], ej2v[ig[i]],
            p['jmag'][i], p['ejmag'][i]
        )
        cp['mj'] = np.append(cp['mj'], t)
        cp['ej'] = np.append(cp['ej'], et)
        t, et, s = pairmag_vec(
            h2v[ig[i]], eh2v[ig[i]],
            p['hmag'][i], p['ehmag'][i]
        )
        cp['mh'] = np.append(cp['mh'], t)
        cp['eh'] = np.append(cp['eh'], et)
        t, et, s = pairmag_vec(
            k2v[ig[i]], ek2v[ig[i]],
            p['kmag'][i], p['ekmag'][i]
        )
        cp['mk'] = np.append(cp['mk'], t)
        cp['ek'] = np.append(cp['ek'], et)
        #
        t, et, s = pairmag_vec(
            p2m['pmra'][ig[i]], p2m['pmra_error'][ig[i]],
            p['pmra'][i], p['epmra'][i]
        )
        cp['pmra'] = np.append(cp['pmra'], t)
        cp['epmra'] = np.append(cp['epmra'], et)
        t, et, s = pairmag_vec(
            p2m['pmdec'][ig[i]], p2m['pmdec_error'][ig[i]],
            p['pmdec'][i], p['epmdec'][i]
        )
        cp['pmdec'] = np.append(cp['pmdec'], t)
        cp['epmdec'] = np.append(cp['epmdec'], et)
        t, et, s = pairmag_vec(
            p2m['parallax'][ig[i]], p2m['parallax_error'][ig[i]],
            p['plx'][i], p['eplx'][i]
        )
        cp['plx'] = np.append(cp['plx'], t)
        cp['eplx'] = np.append(cp['eplx'], et)

        cp['src'] = np.append(cp['src'], s)

        done2[ig[i]] = 1.0
        donev[i] = 1.0

    i = np.where(done2 == 0.0)[0]
    cp['ra'] = np.append(cp['ra'], p2m['ra'][i])
    cp['dec'] = np.append(cp['dec'], p2m['dec'][i])
    cp['mz'] = np.append(cp['mz'], 999.*np.ones(len(i)))
    cp['ez'] = np.append(cp['ez'], 999.*np.ones(len(i)))
    cp['my'] = np.append(cp['my'], 999.*np.ones(len(i)))
    cp['ey'] = np.append(cp['ey'], 999.*np.ones(len(i)))
    cp['mj'] = np.append(cp['mj'], j2v[i])
    cp['ej'] = np.append(cp['ej'], p2m['j_msigcom'][i])
    cp['mh'] = np.append(cp['mh'], h2v[i])
    cp['eh'] = np.append(cp['eh'], p2m['k_msigcom'][i])
    cp['mk'] = np.append(cp['mk'], k2v[i])
    cp['ek'] = np.append(cp['ek'], p2m['k_msigcom'][i])
    cp['pmra'] = np.append(cp['pmra'], p2m['pmra'][i])
    cp['epmra'] = np.append(cp['epmra'], p2m['pmra_error'][i])
    cp['pmdec'] = np.append(cp['pmdec'], p2m['pmdec'][i])
    cp['epmdec'] = np.append(cp['epmdec'], p2m['pmdec_error'][i])
    cp['plx'] = np.append(cp['plx'], p2m['parallax'][i])
    cp['eplx'] = np.append(cp['eplx'], p2m['parallax_error'][i])
    cp['src'] = np.append(cp['src'], np.ones(len(i)))

    i = np.where(donev == 0.0)[0]
    cp['ra'] = np.append(cp['ra'], p['ra'][i])
    cp['dec'] = np.append(cp['dec'], p['dec'][i])
    cp['mz'] = np.append(cp['mz'], p['zmag'][i])
    cp['ez'] = np.append(cp['ez'], p['ezmag'][i])
    cp['my'] = np.append(cp['my'], p['ymag'][i])
    cp['ey'] = np.append(cp['ey'], p['eymag'][i])
    cp['mj'] = np.append(cp['mj'], p['jmag'][i])
    cp['ej'] = np.append(cp['ej'], p['ejmag'][i])
    cp['mh'] = np.append(cp['mh'], p['hmag'][i])
    cp['eh'] = np.append(cp['eh'], p['ehmag'][i])
    cp['mk'] = np.append(cp['mk'], p['kmag'][i])
    cp['ek'] = np.append(cp['ek'], p['ekmag'][i])
    cp['pmra'] = np.append(cp['pmra'], p['pmra'][i])
    cp['epmra'] = np.append(cp['epmra'], p['epmra'][i])
    cp['pmdec'] = np.append(cp['pmdec'], p['pmdec'][i])
    cp['epmdec'] = np.append(cp['epmdec'], p['epmdec'][i])
    cp['plx'] = np.append(cp['plx'], p['plx'][i])
    cp['eplx'] = np.append(cp['eplx'], p['eplx'][i])
    cp['src'] = np.append(cp['src'], 10.*np.ones(len(i)))

    for this_key in cp.keys():
        cp[this_key][cp[this_key] == None] = 999.
        cp[this_key][cp[this_key] == np.inf] = 999.

    temp = open(name+'_combi.pk', 'wb')
    pk.dump(cp, temp)
    temp.close()
    print('Wrote ' + name + ' to disc, compressing')
    call(['gzip '+name+'_combi.pk'], shell=True)

########################################################################


if __name__ == '__main__':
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
    fil_cat.close()

    cl_done = []
    for this_file in os.listdir():
        if (this_file.find('pk') > -1):
            temp = this_file.replace('.gz', '')
            temp = temp.replace('_combi.pk', '')

            cl_done.append(temp)

    pool = mp.Pool(processes=4)
    processes = []
    # final_desp=[]

    for i in range(len(ra_cen)):
        if name[i] in cl_done:
            print(name[i] + ' already done')
            continue

        rad_q = np.clip(5.0 * rad[i], 1./3., 2)
        if name[i] == 'Ruprecht_130':
            rad_q = 0.3
        if name[i] == 'NGC_6231':
            rad_q = 1.0
        processes.append(pool.apply_async(
            get_combi,
            args=(ra_cen[i], dec_cen[i], rad_q, name[i],
                  )
        ))
    pool.close()
    pool.join()
