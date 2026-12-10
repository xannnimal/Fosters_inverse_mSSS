#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 29 15:17:10 2026

@author: Alexandria McPherson

Rewriting all the MATLAB functions involved in mSSS into Python
Original MATLAB functions written  by Samu Taulu and Alexandria McPherson

changes for user clarity Oct 2026
"""

import numpy as np
from scipy.special import lpmv
import mne


def spharm(theta, phi, l, m):
    """
    Compute spherical harmonics Y_l^m(theta, phi)
    
    Parameters:
    -----------
    theta : float or array
        Polar angle (colatitude)
    phi : float or array
        Azimuthal angle
    l : int
        Degree (l >= 0)
    m : int
        Order (-l <= m <= l)
    
    Returns:
    --------
    Y : complex float or array
        Spherical harmonics
    """
    # Compute normalization factor
    scale = np.sqrt((2*l + 1) * np.prod(np.arange(1, l - m + 1)) / 
                    (4 * np.pi * np.prod(np.arange(1, l + m + 1))))
    
    if m < 0:
        # For negative m
        abs_m = abs(m)
        p = lpmv(abs_m, l, np.cos(theta))
        Y = scale * ((-1)**abs_m) * (np.prod(np.arange(1, l - abs_m + 1)) / 
                                      np.prod(np.arange(1, l + abs_m + 1))) * p
    elif m > 0:
        # For positive m
        p = lpmv(m, l, np.cos(theta))
        Y = scale * p
    else:
        # For m = 0
        p = lpmv(0, l, np.cos(theta))
        Y = scale * p
    
    # Multiply by complex exponential e^(i*m*phi)
    Y = Y * (np.cos(m * phi) + 1j * np.sin(m * phi))
    
    return Y


def vsh_modified_out(theta, phi, l, m):
    """
    Vector spherical harmonic function modified from Hill's function
    W_lm for quantum numbers l and m. Angles theta and phi should be
    given in radians.
    
    Parameters:
    -----------
    theta : float or array
        Polar angle (colatitude) in radians
    phi : float or array
        Azimuthal angle in radians
    l : int
        Degree (l >= 0)
    m : int
        Order (-l <= m <= l)
    
    Returns:
    --------
    Wm : numpy array of length 3
        Vector spherical harmonic external components [Wm1, Wm2, Wm3]
    """
    
    scale = 1
    scale_sph = ((-1)**m * np.sqrt((2*l + 1) * np.prod(np.arange(1, l - m + 1)) / 
                                    (4 * np.pi * np.prod(np.arange(1, l + m + 1)))))
    
    scale_minus = 1 / ((-1)**(m - 1) * np.sqrt((2*l + 1) * 
                                                np.prod(np.arange(1, l - (m - 1) + 1)) / 
                                                (4 * np.pi * np.prod(np.arange(1, l + (m - 1) + 1)))))
    
    scale_plus = 1 / ((-1)**(m + 1) * np.sqrt((2*l + 1) * 
                                               np.prod(np.arange(1, l - (m + 1) + 1)) / 
                                               (4 * np.pi * np.prod(np.arange(1, l + (m + 1) + 1)))))
    
    # Compute spherical harmonics
    Y = spharm(theta, phi, l, m)
    
    if m > -l:
        Yminus = spharm(theta, phi, l, m - 1)
    else:
        Yminus = 0
    
    if m < l:
        Yplus = spharm(theta, phi, l, m + 1)
    else:
        Yplus = 0
    
    # Compute dY/dtheta
    dY = (0.5 * scale_sph * 
          ((l + m) * (l - m + 1) * scale_minus * Yminus * 
           (np.cos(phi) + 1j * np.sin(phi)) - 
           scale_plus * Yplus * (np.cos(-phi) + 1j * np.sin(-phi))))
    
    # Prevent division by zero
    if np.isscalar(theta):
        if theta == 0:
            theta = np.finfo(float).eps
    else:
        theta = np.where(theta == 0, np.finfo(float).eps, theta)
    
    # Compute vector components
    Wm = np.zeros(3, dtype=complex)
    Wm[0] = scale * l * Y
    Wm[1] = scale * dY
    Wm[2] = scale * (1j * m / np.sin(theta)) * Y
    
    return Wm


def vsh_modified_in(theta, phi, l, m):
    """
    Vector spherical harmonic function modified from Hill's function
    V_lm for quantum numbers l and m. Angles theta and phi should be
    given in radians.
    
    Parameters:
    -----------
    theta : float or array
        Polar angle (colatitude) in radians
    phi : float or array
        Azimuthal angle in radians
    l : int
        Degree (l >= 0)
    m : int
        Order (-l <= m <= l)
    
    Returns:
    --------
    Vm : numpy array of length 3
        Vector spherical harmonic interior components [Vm1, Vm2, Vm3]
    """
    
    scale = 1
    scale_sph = ((-1)**m * np.sqrt((2*l + 1) * np.prod(np.arange(1, l - m + 1)) / 
                                    (4 * np.pi * np.prod(np.arange(1, l + m + 1)))))
    
    scale_minus = 1 / ((-1)**(m - 1) * np.sqrt((2*l + 1) * 
                                                np.prod(np.arange(1, l - (m - 1) + 1)) / 
                                                (4 * np.pi * np.prod(np.arange(1, l + (m - 1) + 1)))))
    
    scale_plus = 1 / ((-1)**(m + 1) * np.sqrt((2*l + 1) * 
                                               np.prod(np.arange(1, l - (m + 1) + 1)) / 
                                               (4 * np.pi * np.prod(np.arange(1, l + (m + 1) + 1)))))
    
    # Compute spherical harmonics
    Y = spharm(theta, phi, l, m)
    
    if m > -l:
        Yminus = spharm(theta, phi, l, m - 1)
    else:
        Yminus = 0
    
    if m < l:
        Yplus = spharm(theta, phi, l, m + 1)
    else:
        Yplus = 0
    
    # Compute dY/dtheta
    dY = (0.5 * scale_sph * 
          ((l + m) * (l - m + 1) * scale_minus * Yminus * 
           (np.cos(phi) + 1j * np.sin(phi)) - 
           scale_plus * Yplus * (np.cos(-phi) + 1j * np.sin(-phi))))
    
    # Prevent division by zero
    if np.isscalar(theta):
        if theta == 0:
            theta = np.finfo(float).eps
    else:
        theta = np.where(theta == 0, np.finfo(float).eps, theta)
    
    # Compute vector components
    Vm = np.zeros(3, dtype=complex)
    Vm[0] = scale * (-(l + 1)) * Y
    Vm[1] = scale * dY
    Vm[2] = scale * (1j * m / np.sin(theta)) * Y
    
    return Vm

def Sin_vsh_vv(r_sphere, R, EX, EY, EZ, ch_types, Lin):
    """
    Calculate the internal SSS basis Sin using vector spherical harmonics
    
    Parameters:
    -----------
    r_sphere : numpy array of shape (3,)
        Sphere center position
    R : numpy array of shape (3, nchan)
        Sensor positions
    EX : numpy array of shape (3, nchan)
        X-direction unit vectors for sensors
    EY : numpy array of shape (3, nchan)
        Y-direction unit vectors for sensors
    EZ : numpy array of shape (3, nchan)
        Z-direction unit vectors for sensors
    ch_types : numpy array of length nchan
        Channel types (0 for GRAD, 1 for MAG)
    Lin : int
        Maximum degree for spherical harmonics
    
    Returns:
    --------
    Sin : numpy array of shape (nchan, nbasis)
        SSS basis matrix
    SNin : numpy array of shape (nchan, nbasis)
        Normalized SSS basis matrix
    """
    
    MAG = 1
    GRAD = 0
    mu0 = 1.25664e-6  # Permeability of vacuum
    
    # For numerical surface integration:
    mag_size = 21e-3
    baseline = 16.69e-3
    d = np.sqrt(3/5) * mag_size / 2
    dx1 = 5.89e-3
    dx2 = 10.8e-3
    dy = 6.71e-3
    
    Dmag = np.array([[0, d, -d, -d, d, 0, 0, d, -d],
                     [0, d, d, -d, -d, d, -d, 0, 0]])
    
    Dgrad = np.array([[dx1, dx2, dx1, dx2, -dx1, -dx2, -dx1, -dx2],
                      [dy, dy, -dy, -dy, dy, dy, -dy, -dy]])
    
    weights_mag = np.array([16/81, 25/324, 25/324, 25/324, 25/324, 
                            10/81, 10/81, 10/81, 10/81])
    
    weights_grad = np.zeros(8)
    for j in range(8):
        if j < 4:
            weights_grad[j] = 1 / (4 * baseline)
        else:
            weights_grad[j] = -1 / (4 * baseline)
    
    nchan = len(ch_types)
    nbasis = sum(2*l + 1 for l in range(1, Lin + 1))
    Sin = np.zeros((nchan, nbasis), dtype=complex)
    
    for ch in range(nchan):
        count = 0
        R_ch = R[:, ch] - r_sphere
        
        if ch_types[ch] == GRAD:
            D = Dgrad
            weights = weights_grad
        elif ch_types[ch] == MAG:
            D = Dmag
            weights = weights_mag
        else:
            raise ValueError('Unknown sensor type!')
        
        for l in range(1, Lin + 1):
            for m in range(-l, l + 1):
                Sin[ch, count] = -mu0 * _vsh_response_in(R_ch, EX[:, ch], EY[:, ch], 
                                                      EZ[:, ch], D, weights, l, m)
                count += 1
    
    # Scale magnetometer channels by 100
    for i in range(Sin.shape[0]):
        if ch_types[i] == 1:
            Sin[i, :] = Sin[i, :] * 100
    
    # Normalize columns
    SNin = np.zeros_like(Sin)
    for j in range(Sin.shape[1]):
        col_norm = np.linalg.norm(Sin[:, j])
        if col_norm > 0:  # Check for zero norm to avoid division by zero
            SNin[:, j] = Sin[:, j] / col_norm
        else:
            SNin[:, j] = Sin[:, j]  # Keep as zero or handle differently
        
    return Sin, SNin


def _vsh_response_in(r, ex, ey, ez, D, weights, l, m):
    """
    Helper function to compute internal VSH for a single sensor
    
    Parameters:
    -----------
    r : numpy array of shape (3,)
        Sensor position (relative to sphere center)
    ex, ey, ez : numpy array of shape (3,)
        Sensor orientation unit vectors
    D : numpy array of shape (2, npoints)
        Integration point offsets
    weights : numpy array of length npoints
        Integration weights
    l : int
        Spherical harmonic degree
    m : int
        Spherical harmonic order
    
    Returns:
    --------
    Sin_element : complex float
        VSH expansion
    """
    
    npoints = len(weights)
    V = np.zeros((3, npoints), dtype=complex)
    
    for j in range(npoints):
        r_this = r + D[0, j] * ex + D[1, j] * ey
        rn = np.linalg.norm(r_this)
        theta = np.arccos(r_this[2] / rn)
        phi = np.arctan2(r_this[1], r_this[0])
        
        sint = np.sin(theta)
        sinp = np.sin(phi)
        cost = np.cos(theta)
        cosp = np.cos(phi)
        
        vs = vsh_modified_in(theta, phi, l, m) / rn**(l + 2)
        
        V[0, j] = vs[0] * sint * cosp + vs[1] * cost * cosp - vs[2] * sinp
        V[1, j] = vs[0] * sint * sinp + vs[1] * cost * sinp + vs[2] * cosp
        V[2, j] = vs[0] * cost - vs[1] * sint
    
    Sin_element = np.dot(V @ weights, ez)
    return Sin_element


def Sout_vsh_vv(r_sphere, R, EX, EY, EZ, ch_types, Lout):
    """
    Calculate the external SSS basis Sout using vector spherical harmonics
    
    Parameters:
    -----------
    r_sphere : numpy array of shape (3,)
        Sphere center position
    R : numpy array of shape (3, nchan)
        Sensor positions
    EX : numpy array of shape (3, nchan)
        X-direction unit vectors for sensors
    EY : numpy array of shape (3, nchan)
        Y-direction unit vectors for sensors
    EZ : numpy array of shape (3, nchan)
        Z-direction unit vectors for sensors
    ch_types : numpy array of length nchan
        Channel types (0 for GRAD, 1 for MAG)
    Lout : int
        Maximum degree for spherical harmonics
    
    Returns:
    --------
    Sout : numpy array of shape (nchan, nbasis)
        SSS basis matrix
    SNout : numpy array of shape (nchan, nbasis)
        Normalized SSS basis matrix
    """
    
    MAG = 1
    GRAD = 0
    mu0 = 1.25664e-6  # Permeability of vacuum
    
    # For numerical surface integration:
    mag_size = 21e-3
    baseline = 16.69e-3
    d = np.sqrt(3/5) * mag_size / 2
    dx1 = 5.89e-3
    dx2 = 10.8e-3
    dy = 6.71e-3
    
    Dmag = np.array([[0, d, -d, -d, d, 0, 0, d, -d],
                     [0, d, d, -d, -d, d, -d, 0, 0]])
    
    Dgrad = np.array([[dx1, dx2, dx1, dx2, -dx1, -dx2, -dx1, -dx2],
                      [dy, dy, -dy, -dy, dy, dy, -dy, -dy]])
    
    weights_mag = np.array([16/81, 25/324, 25/324, 25/324, 25/324, 
                            10/81, 10/81, 10/81, 10/81])
    
    weights_grad = np.zeros(8)
    for j in range(8):
        if j < 4:
            weights_grad[j] = 1 / (4 * baseline)
        else:
            weights_grad[j] = -1 / (4 * baseline)
    
    nchan = len(ch_types)
    nbasis = sum(2*l + 1 for l in range(1, Lout + 1))
    Sout = np.zeros((nchan, nbasis), dtype=complex)
    
    for ch in range(nchan):
        count = 0
        R_ch = R[:, ch] - r_sphere
        
        if ch_types[ch] == GRAD:
            D = Dgrad
            weights = weights_grad
        elif ch_types[ch] == MAG:
            D = Dmag
            weights = weights_mag
        else:
            raise ValueError('Unknown sensor type!')
        
        for l in range(1, Lout + 1):
            for m in range(-l, l + 1):
                Sout[ch, count] = -mu0 * _vsh_response_out(R_ch, EX[:, ch], EY[:, ch], 
                                                       EZ[:, ch], D, weights, l, m)
                count += 1
    
    # Scale magnetometer channels by 100
    for i in range(Sout.shape[0]):
        if ch_types[i] == 1:  # every third is a magnetometer
            Sout[i, :] = Sout[i, :] * 100
    
    # Normalize columns
    SNout = np.zeros_like(Sout)
    for j in range(Sout.shape[1]):
        col_norm = np.linalg.norm(Sout[:, j])
        if col_norm > np.finfo(float).eps:
            SNout[:, j] = Sout[:, j] / col_norm
        else:
            SNout[:, j] = 0
    
    return Sout, SNout


def _vsh_response_out(r, ex, ey, ez, D, weights, l, m):
    """
    Helper function to compute external VSH for a single sensor
    
    Parameters:
    -----------
    r : numpy array of shape (3,)
        Sensor position (relative to sphere center)
    ex, ey, ez : numpy array of shape (3,)
        Sensor orientation unit vectors
    D : numpy array of shape (2, npoints)
        Integration point offsets
    weights : numpy array of length npoints
        Integration weights
    l : int
        Spherical harmonic degree
    m : int
        Spherical harmonic order
    
    Returns:
    --------
    Sout_element : complex float
        VSH response value
    """
    
    npoints = len(weights)
    W = np.zeros((3, npoints), dtype=complex)
    
    for j in range(npoints):
        r_this = r + D[0, j] * ex + D[1, j] * ey
        rn = np.linalg.norm(r_this)
        theta = np.arccos(r_this[2] / rn)
        phi = np.arctan2(r_this[1], r_this[0])
        
        sint = np.sin(theta)
        sinp = np.sin(phi)
        cost = np.cos(theta)
        cosp = np.cos(phi)
        
        ws = vsh_modified_out(theta, phi, l, m) * rn**(l - 1)
        
        W[0, j] = ws[0] * sint * cosp + ws[1] * cost * cosp - ws[2] * sinp
        W[1, j] = ws[0] * sint * sinp + ws[1] * cost * sinp + ws[2] * cosp
        W[2, j] = ws[0] * cost - ws[1] * sint
    
    Sout_element = np.dot(W @ weights, ez)
    
    return Sout_element

def _fosters_inverse(S,pS,N,phi_0):
    """
    Parameters
    ----------
    S : matrix nchan x vectors
        either SSS or mSSS
    N : 2D square matrix, (number of sensors) X (number of sensors)
        Sensor noise covariance matrix, calculated using empircial covariance
        implemented in mne.compute_raw_covariance

    Returns
    -------
    data_fosters : 2D matrix, (number of sensors) X (time)
        Matrix containing data corresponding to each MEG channel over time after
        reconstruction with Fosters Inverse preprocessing
    """
    ## setup Foster's Inverse- calculate Matrix B and vector b
    #pS= np.linalg.pinv(S)
    XN = pS @ phi_0
    alpha = np.transpose(XN)
    alpha_cov_norm = np.cov(XN)
    S_star = np.transpose(np.conj(S))
    first = np.linalg.pinv(S@alpha_cov_norm@S_star +N)
    B = alpha_cov_norm @ S_star @ first
    m_alpha = np.transpose(np.mean(alpha,0))
    ## change to MNE-Python PR API
    b = m_alpha - B @ np.mean(phi_0, axis=1)
    #b = m_alpha - B@S@m_alpha
    x_bar = np.zeros_like(XN)
    
    ## calculate Foster's Inverse estimate of multipole moments
    for i in range(0,np.shape(phi_0)[1]):
        x_bar[:,i]=B@phi_0[:,i] + b
    
    ## use new estimate to reconstruct internal data
    data_fosters = np.real(S@x_bar)
    return data_fosters


def apply_preprocessing(raw, Nt, origin=np.zeros(3)):
    """
    Calculate two-origin mSSS basis
    Modified from Matlab Xan McPherson, 2024
    
    Give two centers, code calculates two SSS expansions, then combines them
    based on eSSS and SVD concatenation
    
    Parameters:
    -----------
    origin : numpy array of shape (3,) or (3,2)
        (x,y,z) locations of expansion centers
        Default is (0,0,0) in DEVICE coords, used for Fosters w/SSS
        for mSSS, returned by function FIT_SPHERES_TO_MRI
    raw: MNE.RAW data structure
        ensure BADS are marked and dropped, or interpolated
    do_fos: bool
    Nt: int, numpy array of shape (2,)
        Nt[0]= time start (in seconds) to use for noise covariance calculation
        Nt[1]= time end (in seconds) to use for noise covariance calculation
        Nt=None for mSSS without Fosters inverse
    
    Returns:
    --------
    raw_msss: MNE.RAW data structure
        raw data structure after mSSS preprocessing
    """
    
    ### initialize parameters
    Lin=8
    Lout=3
    meg_picks = mne.pick_types(raw.info, meg=True)
    ch_types = np.array([1 if mne.channel_type(raw.info, idx) == 'mag' else 0 for idx in meg_picks])
    
    ## create data strcutre, indicates in "info" that some preprocessing akin to SSS has happened
    # TODO: modify this step to be more time-efficient
    raw_preprocessed = mne.preprocessing.maxwell_filter(raw, origin=(0.,0.,0.), int_order=Lin, ext_order=Lout, calibration=None, coord_frame='meg', regularize=None, ignore_ref=True, bad_condition='error', mag_scale=100.0, extended_proj=(), verbose=None)  # just to get the info to indicate some Maxwell filtering was done etc.
    phi_0 = raw.get_data(picks='meg')
    
    if np.size(origin)==6:
        print("caltulating mSSS basis for preprocessing...")
        ## get chan positions
        # these are in DEVICE COORDS
        # before change Sep 19 2026: issue is if EOG channel added but with no sensor geometry.
        # fixed by restricting mSSS calculation to actual MEG channels
        R=np.zeros([3,len(meg_picks)])
        EX=np.zeros([3,len(meg_picks)])
        EY=np.zeros([3,len(meg_picks)])
        EZ=np.zeros([3,len(meg_picks)])
        for i, pick in enumerate(meg_picks):
            R[:,i] = np.transpose(raw.info["chs"][pick]["loc"][:3])
            EX[:,i] = np.transpose(raw.info["chs"][pick]["loc"][3:6])
            EY[:,i] = np.transpose(raw.info["chs"][pick]["loc"][6:9])
            EZ[:,i] = np.transpose(raw.info["chs"][pick]["loc"][9:12])
        
        ## transform into HEAD COORDS
        dev_head_t = raw.info["dev_head_t"]["trans"]
        RT = np.matmul(dev_head_t,np.vstack([R, np.ones(np.shape(R)[1])]))[:-1]
        EXT = np.matmul(dev_head_t[:3, :3], EX)
        EYT = np.matmul(dev_head_t[:3, :3], EY)
        EZT = np.matmul(dev_head_t[:3, :3], EZ)
    
        
        # Calculate single VSH expansions from two optimized origins
        _, SNin1 = Sin_vsh_vv(np.transpose(origin[0]), RT, EXT, EYT, EZT, ch_types, Lin)
        _, SNin2 = Sin_vsh_vv(np.transpose(origin[1]), RT, EXT, EYT, EZT, ch_types, Lin)
        
        # Combine VSH expansions into one interior basis
        combined = np.concatenate([SNin1, SNin2], axis=1)
        U, sig_num, _ = np.linalg.svd(combined, full_matrices=True)
        
        # Keep vectors over a significance value > thresh
        thresh = 0.005
        ratio = sig_num / sig_num[0]
        significant_indices = np.where(ratio >= thresh)[0]
        SNin_tot = U[:, significant_indices]
        
        # Calculate exterior VSH basis at origin of system
        _, SNout = Sout_vsh_vv(np.array([0, 0, 0]), R, EX, EY, EZ, ch_types, Lout)
        
        if Nt!=None:
            ## foster's inverse with mSSS
            assert np.size(Nt)==2
            print("Preprocessing data with Foster's inverse with mSSS... ")
            pS = np.linalg.pinv(SNin_tot)
            N = mne.compute_raw_covariance(raw,tmin=Nt[0],tmax=Nt[1],rank="info",method='empirical')["data"]
            data_fosters= _fosters_inverse(SNin_tot, pS, N, phi_0)
            raw_preprocessed._data[meg_picks] = data_fosters
        elif Nt==None: 
            ## just mSSS
            print("Preprocessing data with mSSS... ")
            S=np.concatenate([SNin_tot,SNout],axis=1)
            pS = np.linalg.pinv(S)
            XN = pS @ phi_0
            data_msss = np.real(SNin_tot@XN[:np.shape(SNin_tot)[1],:])
            ## put new mSSS data "raw" structure
            raw_preprocessed._data[meg_picks] = data_msss
        else:
            print("incompatible parameters, please check your input values for Nt")
   
    elif np.size(origin)==3:
        ## do Foster's Inverse with SSS
        print("Preprocessing data with Foster's inverse with SSS... ")
        [S, pS, reg_moments, n_use_in]=mne.preprocessing.compute_maxwell_basis(raw.info, origin=(0.,0.,0.), int_order=Lin, ext_order=Lout, calibration=None, coord_frame='meg', regularize=None, ignore_ref=True, bad_condition='ignore', mag_scale=100.0, extended_proj=(), verbose=None)
        N = mne.compute_raw_covariance(raw,tmin=Nt[0],tmax=Nt[1],rank="info",method='empirical')["data"]
        data_fosters= _fosters_inverse(S[:, :n_use_in], pS[:n_use_in], N, phi_0)
        ## put new Foster's with SSS data "raw" structure
        raw_preprocessed._data[meg_picks] = data_fosters
    else:
        print("incompatible parameters, please check your input values for Origin and Nt")
            
    return raw_preprocessed
    
