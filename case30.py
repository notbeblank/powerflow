import math
import numpy as np

# 在matlab中运行runpf('case30')得到case30的输出结果（默认案例）如下：
# MATPOWER Version 8.1, 12-Jul-2025
# Power Flow -- AC-polar-power formulation

# Newton's method converged in 3 iterations.
# PF successful

# Converged in 0.27 seconds
# ================================================================================
# |     System Summary                                                           |
# ================================================================================

# How many?                How much?              P (MW)            Q (MVAr)
# ---------------------    -------------------  -------------  -----------------
# Buses             30     Total Gen Capacity     335.0         -95.0 to 405.9
# Generators         6     On-line Capacity       335.0         -95.0 to 405.9
# Committed Gens     6     Generation (actual)    191.6             100.4
# Loads             20     Load                   189.2             107.2
#   Fixed           20       Fixed                189.2             107.2
#   Dispatchable     0       Dispatchable          -0.0 of -0.0      -0.0
# Shunts             2     Shunt (inj)             -0.0               0.2
# Branches          41     Losses (I^2 * Z)         2.44              8.99
# Transformers       0     Branch Charging (inj)     -               15.6
# Inter-ties         7     Total Inter-tie Flow    33.2              27.1
# Areas              3

#                           Minimum                      Maximum
#                  -------------------------  --------------------------------
# Voltage Magnitude   0.961 p.u. @ bus 8          1.000 p.u. @ bus 1   
# Voltage Angle      -3.96 deg   @ bus 19         1.48 deg   @ bus 13  
# P Losses (I^2*R)             -                  0.29 MW    @ line 2-6
# Q Losses (I^2*X)             -                  2.10 MVAr  @ line 12-13

# ================================================================================
# |     Bus Data                                                                 |
# ================================================================================
#  Bus      Voltage          Generation             Load        
#   #   Mag(pu) Ang(deg)   P (MW)   Q (MVAr)   P (MW)   Q (MVAr)
# ----- ------- --------  --------  --------  --------  --------
#     1  1.000    0.000*    25.97     -1.00       -         -   
#     2  1.000   -0.415     60.97     32.00     21.70     12.70 
#     3  0.983   -1.522       -         -        2.40      1.20 
#     4  0.980   -1.795       -         -        7.60      1.60 
#     5  0.982   -1.864       -         -         -         -   
#     6  0.973   -2.267       -         -         -         -   
#     7  0.967   -2.652       -         -       22.80     10.90 
#     8  0.961   -2.726       -         -       30.00     30.00 
#     9  0.981   -2.997       -         -         -         -   
#    10  0.984   -3.375       -         -        5.80      2.00 
#    11  0.981   -2.997       -         -         -         -   
#    12  0.985   -1.537       -         -       11.20      7.50 
#    13  1.000    1.476     37.00     11.35       -         -   
#    14  0.977   -2.308       -         -        6.20      1.60 
#    15  0.980   -2.312       -         -        8.20      2.50 
#    16  0.977   -2.644       -         -        3.50      1.80 
#    17  0.977   -3.392       -         -        9.00      5.80 
#    18  0.968   -3.478       -         -        3.20      0.90 
#    19  0.965   -3.958       -         -        9.50      3.40 
#    20  0.969   -3.871       -         -        2.20      0.70 
#    21  0.993   -3.488       -         -       17.50     11.20 
#    22  1.000   -3.393     21.59     39.57       -         -   
#    23  1.000   -1.589     19.20      7.95      3.20      1.60 
#    24  0.989   -2.631       -         -        8.70      6.70 
#    25  0.990   -1.690       -         -         -         -   
#    26  0.972   -2.139       -         -        3.50      2.30 
#    27  1.000   -0.828     26.91     10.54       -         -   
#    28  0.975   -2.266       -         -         -         -   
#    29  0.980   -2.128       -         -        2.40      0.90 
#    30  0.968   -3.042       -         -       10.60      1.90 
#                         --------  --------  --------  --------
#                Total:    191.64    100.41    189.20    107.20

# ================================================================================
# |     Branch Data                                                              |
# ================================================================================
# Brnch   From   To    From Bus Injection   To Bus Injection     Loss (I^2 * Z)  
#   #     Bus    Bus    P (MW)   Q (MVAr)   P (MW)   Q (MVAr)   P (MW)   Q (MVAr)
# -----  -----  -----  --------  --------  --------  --------  --------  --------
#    1      1      2     10.89     -5.09    -10.86      2.17     0.026      0.08
#    2      1      3     15.08      4.09    -14.96     -5.57     0.127      0.48
#    3      2      4     16.07      5.21    -15.89     -6.66     0.178      0.50
#    4      3      4     12.56      4.37    -12.54     -4.30     0.018      0.07
#    5      2      5     13.79      4.51    -13.68     -6.03     0.110      0.44
#    6      2      6     20.28      7.42    -19.99     -8.50     0.289      0.87
#    7      4      6     22.50     11.38    -22.43    -11.12     0.066      0.26
#    8      5      7     13.68      6.21    -13.56     -6.88     0.120      0.29
#    9      6      7      9.27      3.17     -9.24     -4.02     0.031      0.08
#   10      6      8     24.82     24.43    -24.69    -23.92     0.128      0.51
#   11      6      9      5.79     -3.36     -5.79      3.46     0.000      0.10
#   12      6     10      3.31     -1.92     -3.31      2.00     0.000      0.09
#   13      9     11      0.00      0.00      0.00      0.00     0.000      0.00
#   14      9     10      5.79     -3.46     -5.79      3.51     0.000      0.05
#   15      4     12     -1.67     -2.02      1.67      2.04    -0.000      0.02
#   16     12     13    -37.00     -9.26     37.00     11.35     0.000      2.10
#   17     12     14      5.39      0.88     -5.35     -0.80     0.037      0.08
#   18     12     15      9.48     -1.06     -9.41      1.19     0.066      0.12
#   19     12     16      9.26     -0.10     -9.18      0.28     0.080      0.18
#   20     14     15     -0.85     -0.80      0.85      0.80     0.003      0.00
#   21     16     17      5.68     -2.08     -5.65      2.15     0.031      0.07
#   22     15     18      9.16      0.76     -9.07     -0.57     0.097      0.19
#   23     18     19      5.87     -0.33     -5.85      0.38     0.022      0.05
#   24     19     20     -3.65     -3.78      3.66      3.80     0.009      0.02
#   25     10     20      5.92      4.62     -5.86     -4.50     0.052      0.12
#   26     10     17      3.37      8.01     -3.35     -7.95     0.023      0.06
#   27     10     21     -2.23    -11.67      2.28     11.77     0.044      0.10
#   28     10     22     -3.75     -8.48      3.82      8.62     0.062      0.13
#   29     21     22    -19.78    -22.97     19.87     23.16     0.093      0.19
#   30     15     23     -8.81     -5.25      8.91      5.47     0.109      0.22
#   31     22     24     -2.10      7.80      2.18     -7.68     0.078      0.12
#   32     23     24      7.09      0.88     -7.02     -0.75     0.066      0.14
#   33     24     25     -3.86      1.77      3.89     -1.71     0.035      0.06
#   34     25     26      3.55      2.37     -3.50     -2.30     0.046      0.07
#   35     25     27     -7.44     -0.66      7.50      0.78     0.063      0.12
#   36     28     27     -6.11     -6.08      6.11      6.40    -0.000      0.31
#   37     27     29      6.17      1.68     -6.08     -1.51     0.090      0.17
#   38     27     30      7.12      1.67     -6.95     -1.35     0.171      0.32
#   39     29     30      3.68      0.61     -3.65     -0.55     0.035      0.07
#   40      8     28     -5.31     -6.08      5.34      4.33     0.036      0.12
#   41      6     28     -0.77     -2.70      0.77      1.75     0.001      0.00
#                                                              --------  --------
#                                                     Total:     2.444      8.99


# case30的原始数据如下：
#  -----  system MVA base -----  
# mpc.baseMVA = 100;

#  -----  bus data -----  
# bus_i	type	Pd	Qd	Gs	Bs	area	Vm	Va	baseKV	zone	Vmax	Vmin
# mpc.bus = [
# 	1	3	0	0	0	0	1	1	0	135	1	1.05	0.95;
# 	2	2	21.7	12.7	0	0	1	1	0	135	1	1.1	0.95;
# 	3	1	2.4	1.2	0	0	1	1	0	135	1	1.05	0.95;
# 	4	1	7.6	1.6	0	0	1	1	0	135	1	1.05	0.95;
# 	5	1	0	0	0	0.19	1	1	0	135	1	1.05	0.95;
# 	6	1	0	0	0	0	1	1	0	135	1	1.05	0.95;
# 	7	1	22.8	10.9	0	0	1	1	0	135	1	1.05	0.95;
# 	8	1	30	30	0	0	1	1	0	135	1	1.05	0.95;
# 	9	1	0	0	0	0	1	1	0	135	1	1.05	0.95;
# 	10	1	5.8	2	0	0	3	1	0	135	1	1.05	0.95;
# 	11	1	0	0	0	0	1	1	0	135	1	1.05	0.95;
# 	12	1	11.2	7.5	0	0	2	1	0	135	1	1.05	0.95;
# 	13	2	0	0	0	0	2	1	0	135	1	1.1	0.95;
# 	14	1	6.2	1.6	0	0	2	1	0	135	1	1.05	0.95;
# 	15	1	8.2	2.5	0	0	2	1	0	135	1	1.05	0.95;
# 	16	1	3.5	1.8	0	0	2	1	0	135	1	1.05	0.95;
# 	17	1	9	5.8	0	0	2	1	0	135	1	1.05	0.95;
# 	18	1	3.2	0.9	0	0	2	1	0	135	1	1.05	0.95;
# 	19	1	9.5	3.4	0	0	2	1	0	135	1	1.05	0.95;
# 	20	1	2.2	0.7	0	0	2	1	0	135	1	1.05	0.95;
# 	21	1	17.5	11.2	0	0	3	1	0	135	1	1.05	0.95;
# 	22	2	0	0	0	0	3	1	0	135	1	1.1	0.95;
# 	23	2	3.2	1.6	0	0	2	1	0	135	1	1.1	0.95;
# 	24	1	8.7	6.7	0	0.04	3	1	0	135	1	1.05	0.95;
# 	25	1	0	0	0	0	3	1	0	135	1	1.05	0.95;
# 	26	1	3.5	2.3	0	0	3	1	0	135	1	1.05	0.95;
# 	27	2	0	0	0	0	3	1	0	135	1	1.1	0.95;
# 	28	1	0	0	0	0	1	1	0	135	1	1.05	0.95;
# 	29	1	2.4	0.9	0	0	3	1	0	135	1	1.05	0.95;
# 	30	1	10.6	1.9	0	0	3	1	0	135	1	1.05	0.95;
# ];


#  -----  generator data -----  
#   bus	Pg	Qg	Qmax	Qmin	Vg	mBase	status	Pmax	Pmin	Pc1	Pc2	Qc1min	Qc1max	Qc2min	Qc2max	ramp_agc	ramp_10	ramp_30	ramp_q	apf
# mpc.gen = [
# 	1	23.54	0	150	-20	1	100	1	80	0	0	0	0	0	0	0	0	0	0	0	0;
# 	2	60.97	0	60	-20	1	100	1	80	0	0	0	0	0	0	0	0	0	0	0	0;
# 	22	21.59	0	62.5	-15	1	100	1	50	0	0	0	0	0	0	0	0	0	0	0	0;
# 	27	26.91	0	48.7	-15	1	100	1	55	0	0	0	0	0	0	0	0	0	0	0	0;
# 	23	19.2	0	40	-10	1	100	1	30	0	0	0	0	0	0	0	0	0	0	0	0;
# 	13	37	0	44.7	-15	1	100	1	40	0	0	0	0	0	0	0	0	0	0	0	0;
# ];

#  -----  branch data -----  
# fbus	tbus	r	x	b	rateA	rateB	rateC	ratio	angle	status	angmin	angmax
# mpc.branch = [
# 	1	2	0.02	0.06	0.03	130	130	130	0	0	1	-360	360;
# 	1	3	0.05	0.19	0.02	130	130	130	0	0	1	-360	360;
# 	2	4	0.06	0.17	0.02	65	65	65	0	0	1	-360	360;
# 	3	4	0.01	0.04	0	130	130	130	0	0	1	-360	360;
# 	2	5	0.05	0.2	0.02	130	130	130	0	0	1	-360	360;
# 	2	6	0.06	0.18	0.02	65	65	65	0	0	1	-360	360;
# 	4	6	0.01	0.04	0	90	90	90	0	0	1	-360	360;
# 	5	7	0.05	0.12	0.01	70	70	70	0	0	1	-360	360;
# 	6	7	0.03	0.08	0.01	130	130	130	0	0	1	-360	360;
# 	6	8	0.01	0.04	0	32	32	32	0	0	1	-360	360;
# 	6	9	0	0.21	0	65	65	65	0	0	1	-360	360;
# 	6	10	0	0.56	0	32	32	32	0	0	1	-360	360;
# 	9	11	0	0.21	0	65	65	65	0	0	1	-360	360;
# 	9	10	0	0.11	0	65	65	65	0	0	1	-360	360;
# 	4	12	0	0.26	0	65	65	65	0	0	1	-360	360;
# 	12	13	0	0.14	0	65	65	65	0	0	1	-360	360;
# 	12	14	0.12	0.26	0	32	32	32	0	0	1	-360	360;
# 	12	15	0.07	0.13	0	32	32	32	0	0	1	-360	360;
# 	12	16	0.09	0.2	0	32	32	32	0	0	1	-360	360;
# 	14	15	0.22	0.2	0	16	16	16	0	0	1	-360	360;
# 	16	17	0.08	0.19	0	16	16	16	0	0	1	-360	360;
# 	15	18	0.11	0.22	0	16	16	16	0	0	1	-360	360;
# 	18	19	0.06	0.13	0	16	16	16	0	0	1	-360	360;
# 	19	20	0.03	0.07	0	32	32	32	0	0	1	-360	360;
# 	10	20	0.09	0.21	0	32	32	32	0	0	1	-360	360;
# 	10	17	0.03	0.08	0	32	32	32	0	0	1	-360	360;
# 	10	21	0.03	0.07	0	32	32	32	0	0	1	-360	360;
# 	10	22	0.07	0.15	0	32	32	32	0	0	1	-360	360;
# 	21	22	0.01	0.02	0	32	32	32	0	0	1	-360	360;
# 	15	23	0.1	0.2	0	16	16	16	0	0	1	-360	360;
# 	22	24	0.12	0.18	0	16	16	16	0	0	1	-360	360;
# 	23	24	0.13	0.27	0	16	16	16	0	0	1	-360	360;
# 	24	25	0.19	0.33	0	16	16	16	0	0	1	-360	360;
# 	25	26	0.25	0.38	0	16	16	16	0	0	1	-360	360;
# 	25	27	0.11	0.21	0	16	16	16	0	0	1	-360	360;
# 	28	27	0	0.4	0	65	65	65	0	0	1	-360	360;
# 	27	29	0.22	0.42	0	16	16	16	0	0	1	-360	360;
# 	27	30	0.32	0.6	0	16	16	16	0	0	1	-360	360;
# 	29	30	0.24	0.45	0	16	16	16	0	0	1	-360	360;
# 	8	28	0.06	0.2	0.02	32	32	32	0	0	1	-360	360;
# 	6	28	0.02	0.06	0.01	32	32	32	0	0	1	-360	360;
# ];


# -----  OPF Data  -----
# generator cost data
# 	1	startup	shutdown	n	x1	y1	...	xn	yn
# 	2	startup	shutdown	n	c(n-1)	...	c0
# mpc.gencost = [
# 	2	0	0	3	0.02	2	0;
# 	2	0	0	3	0.0175	1.75	0;
# 	2	0	0	3	0.0625	1	0;
# 	2	0	0	3	0.00834	3.25	0;
# 	2	0	0	3	0.025	3	0;
# 	2	0	0	3	0.025	3	0;
# ];


# 把数据整理如下：
BASE_MVA = 100.0
NUMBER_OF_BUSES = 30

REF_BUS = 0
PV_BUSES = [1, 21, 26, 22, 12]
PQ_BUSES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15,
                16, 17, 18, 19, 20, 23, 24, 25, 27, 28, 29]

ANGLE_BUSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]

BRANCHES = [
    (1, 2, 0.02, 0.06, 0.03),
	(1,	3, 0.05, 0.19, 0.02),
	(2, 4, 0.06, 0.17, 0.02),
	(3, 4, 0.01, 0.04, 0.0),
	(2, 5, 0.05, 0.2, 0.02),
	(2, 6, 0.06, 0.18, 0.02),
	(4, 6, 0.01, 0.04, 0.0),
	(5, 7, 0.05, 0.12, 0.01),
	(6, 7, 0.03, 0.08, 0.01),
	(6, 8, 0.01, 0.04, 0.0),
	(6, 9, 0.0, 0.21, 0.0),
	(6, 10, 0.0, 0.56, 0.0),
	(9, 11, 0.0, 0.21, 0.0),
	(9, 10, 0.0, 0.11, 0.0),
	(4, 12, 0.0, 0.26, 0.0),	
	(12, 13, 0.0, 0.14, 0.0),
	(12, 14, 0.12, 0.26, 0.0),
	(12, 15, 0.07, 0.13, 0.0),
	(12, 16, 0.09, 0.2, 0.0),
	(14, 15, 0.22, 0.2, 0.0),
	(16, 17, 0.08, 0.19, 0.0),
	(15, 18, 0.11, 0.22, 0.0),
	(18, 19, 0.06, 0.13, 0.0),
	(19, 20, 0.03, 0.07, 0.0),
	(10, 20, 0.09, 0.21, 0.0),
	(10, 17, 0.03, 0.08, 0.0),
	(10, 21, 0.03, 0.07, 0.0),
	(10, 22, 0.07, 0.15, 0.0),
	(21, 22, 0.01, 0.02, 0.0),
	(15, 23, 0.1, 0.2, 0.0),
	(22, 24, 0.12, 0.18, 0.0),
	(23, 24, 0.13, 0.27, 0.0),
	(24, 25, 0.19, 0.33, 0.0),
	(25, 26, 0.25, 0.38, 0.0),
	(25, 27, 0.11, 0.21, 0.0),
	(28, 27, 0.0, 0.4, 0.0),
	(27, 29, 0.22, 0.42, 0.0),
	(27, 30, 0.32, 0.6, 0.0),
	(29, 30, 0.24, 0.45, 0.0),
	(8, 28, 0.06, 0.2, 0.02),
	(6, 28, 0.02, 0.06, 0.01)
]


P_SPECIFIED = [0.0000, 0.3927, -0.0240, -0.0760, 0.0000, 0.0000, -0.2280, -0.3000, 0.0000, -0.0580,
               0.0000, -0.1120, 0.3700, -0.0620, -0.0820, -0.0350, -0.0900, -0.0320, -0.0950, -0.0220,
               -0.1750, 0.2159, 0.1600, -0.0870, 0.0000, -0.0350, 0.2691, 0.0000, -0.0240, -0.1060]
Q_SPECIFIED = [0.0000, 0.0000, -0.0120, -0.0160, 0.0000, 0.0000, -0.1090, -0.3000, 0.0000, -0.0200,
               0.0000, -0.0750, 0.0000, -0.0160, -0.0250, -0.0180, -0.0580, -0.0090, -0.0340, -0.0070,
               -0.1120, 0.0000, 0.0000, -0.0670, 0.0000, -0.0230, 0.0000, 0.0000, -0.0090, -0.0190]

VOLTAGE_INITIAL = [1.0] * NUMBER_OF_BUSES
ANGLE_INITIAL = [0.0] * NUMBER_OF_BUSES


MATPOWER_VOLTAGE = [
    1.000, 1.000, 0.983, 0.980, 0.982, 0.973, 0.967, 0.961, 0.981, 0.984,
    0.981, 0.985, 1.000, 0.977, 0.980, 0.977, 0.977, 0.968, 0.965, 0.969,
    0.993, 1.000, 1.000, 0.989, 0.990, 0.972, 1.000, 0.975, 0.980, 0.968
]
MATPOWER_ANGLE_DEGREE = [
    0.000, -0.415, -1.522, -1.795, -1.864, -2.267, -2.652, -2.726, -2.997, -3.375,
    -2.997, -1.537, 1.476, -2.308, -2.312, -2.644, -3.392, -3.478, -3.958, -3.871,
    -3.488, -3.393, -1.589, -2.631, -1.690, -2.139, -0.828, -2.266, -2.128, -3.042
]
MATPOWER_P_INJECT = [
    25.97, 39.27, -2.40, -7.60, 0.00, 0.00, -22.80, -30.00, 0.00, -5.80,
    0.00, -11.20, 37.00, -6.20, -8.20, -3.50, -9.00, -3.20, -9.50, -2.20,
    -17.50, 21.59, 16.00, -8.70, 0.00, -3.50, 26.91, 0.00, -2.40, -10.60
]
MATPOWER_Q_INJECT = [
    -1.00, 19.30, -1.20, -1.60, 0.00, 0.00, -10.90, -30.00, 0.00, -2.00,
    0.00, -7.50, 11.35, -1.60, -2.50, -1.80, -5.80, -0.90, -3.40, -0.70,
    -11.20, 39.57, 6.35, -6.70, 0.00, -2.30, 10.54, 0.00, -0.90, -1.90
]


def make_y_bus():
    y_bus = []
    # 初始化空矩阵
    for num in range(NUMBER_OF_BUSES):
        y_bus.append([0j] * NUMBER_OF_BUSES)

    for from_bus, to_bus, r, x ,b in BRANCHES:
        # 把母线编号转换为Python下标。
        i = from_bus - 1
        j = to_bus - 1

        Y = 1 / complex(r, x)
        # pi 型等值线路两端各有 jb/2 的充电导纳。
        half_Y = complex(0.0, b / 2.0)


        y_bus[i][i] = y_bus[i][i] + Y + half_Y
        y_bus[j][j] = y_bus[j][j] + Y + half_Y

        y_bus[i][j] -= Y
        y_bus[j][i] -= Y

    return y_bus


# 定义函数方便计算节点功率
def cal_power(V, angle, Ybus):
    p_cal = [0.0] * NUMBER_OF_BUSES
    q_cal = [0.0] * NUMBER_OF_BUSES

    for i in range(NUMBER_OF_BUSES):
        for j in range(NUMBER_OF_BUSES):
            G = Ybus[i][j].real
            B = Ybus[i][j].imag

            sigma_ij = angle[i] - angle[j]
            p_cal[i] += V[i] * V[j] * (G * math.cos(sigma_ij) + B * math.sin(sigma_ij))
            q_cal[i] += V[i] * V[j] * (G * math.sin(sigma_ij) - B * math.cos(sigma_ij))

    return p_cal, q_cal


def Jacob_matrix(V, angle, p_cal, q_cal, Ybus):
    Jacob = []

    # 矩阵长宽均为2*PQ节点个数 + PV节点个数
    # 在case9中，有6个PQ节点，2个PV节点，所以矩阵长宽均为14
    angle_size = len(PQ_BUSES) + len(PV_BUSES)
    voltage_size = len(PQ_BUSES)
    matrix_size = angle_size + voltage_size

    for num in range(matrix_size):
        Jacob.append([0.0] * matrix_size)

    # 先算左上角H，H为长宽均为angle_size的矩阵
    # 当i不等于j时，H_ij = -V_i * V_j * (G_ij * sin(signa_ij) - B_ij * cos(sigma_ij))
    # 当i等于j时，H_ii = Q_i + B_ii * V_i^2
    for i in range(angle_size):
        bus_i = ANGLE_BUSES[i]
        for j in range(angle_size):
            bus_j = ANGLE_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[i][j] =  q_cal[bus_i] + B * V[bus_i] * V[bus_i]
            else:
                sigma_ij = angle[bus_i] - angle[bus_j]
                Jacob[i][j] = -V[bus_i] * V[bus_j] * (G * math.sin(sigma_ij) - B * math.cos(sigma_ij))

    # 再算右上角N，N为angle_size * voltage_size的矩阵
    # 当i不等于j时，N_ij = -V_i * V_j * (G_ij * cos(signa_ij) + B_ij * sin(sigma_ij))
    # 当i等于j时，N_ii = -P_i - G_ii * V_i * V_i
    for i in range(angle_size):
        bus_i = ANGLE_BUSES[i]
        for j in range(voltage_size):
            bus_j = PQ_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[i][angle_size + j] = -p_cal[bus_i] - G * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[i][angle_size + j] = -V[bus_i] * V[bus_j] * (G * math.cos(sigma) + B * math.sin(sigma))

    # 接下来算左下角K，K为voltage_size * angle_size的矩阵
    # 当i不等于j时，K_ij = V_i * V_j * (G_ij * cos(signa_ij) + B_ij * sin(sigma_ij))
    # 当i等于j时，K_ii = -P_i + G_ii * V_i * V_i
    for i in range(voltage_size):
        bus_i = PQ_BUSES[i]
        for j in range(angle_size):
            bus_j = ANGLE_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[angle_size + i][j] = -p_cal[bus_i] + G * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[angle_size + i][j] = V[bus_i] * V[bus_j] * (G * math.cos(sigma) + B * math.sin(sigma))
    

    # 最后算右下角L，L为长宽均为voltage_size的矩阵
    # 当i不等于j时，L_ij = -V_i * V_j * (G_ij * sin(signa_ij) - B_ij * cos(sigma_ij))
    # 当i等于j时，L_ii = -Q_i + B_ii * V_i *V_i
    for i in range(voltage_size):
        bus_i = PQ_BUSES[i]
        for j in range(voltage_size):
            bus_j = PQ_BUSES[j]
            G = Ybus[bus_i][bus_j].real
            B = Ybus[bus_i][bus_j].imag

            if bus_i == bus_j:
                Jacob[angle_size + i][angle_size + j] = -q_cal[bus_i] + B * V[bus_i] * V[bus_i]
            else:
                sigma = angle[bus_i] - angle[bus_j]
                Jacob[angle_size + i][angle_size + j] = -V[bus_i] * V[bus_j] * (G * math.sin(sigma) - B * math.cos(sigma))


    return Jacob


def newton(voltage, Angle, tolerance = 1e-8, maximum_iterations = 10):
    Y_bus = make_y_bus()

    converged = False

    for iteration in range(maximum_iterations + 1):
        p_cal, q_cal = cal_power(voltage, Angle, Y_bus)

        error_vector= []
        for i in ANGLE_BUSES:
            error_vector.append(P_SPECIFIED[i] - p_cal[i])
        
        for i in PQ_BUSES:
            error_vector.append(Q_SPECIFIED[i] - q_cal[i])

        if max(abs(value) for value in error_vector) < tolerance:
            converged = True
            break

        if iteration == maximum_iterations:
            break

        jacob = Jacob_matrix(voltage, Angle, p_cal, q_cal, Y_bus)
        
        jacob_np = np.array(jacob, dtype=float)
        error_np = np.array(error_vector, dtype=float)
        correction_vector = np.linalg.solve(jacob_np, -error_np)

        for position in range(len(ANGLE_BUSES)):
            Angle[ANGLE_BUSES[position]] += correction_vector[position]

       
        for position in range(len(PQ_BUSES)):
            bus = PQ_BUSES[position]
            voltage[bus] += voltage[bus] * correction_vector[len(ANGLE_BUSES) + position]

    if not converged:
        print("潮流计算没有收敛")
        return
    
    p_cal, q_cal = cal_power(voltage, Angle, Y_bus)

    print("潮流计算收敛")
    print("各节点计算结果：")
    print("节点  类型  电压幅值/p.u.  与Matpower结果差值/p.u.  " 
    "电压相角/度  与Matpower结果差值/度  P注入/MW  与Matpower结果差值/MW  " 
    "Q注入/Mvar  与Matpower结果差值/Mvar")

    for i in range(NUMBER_OF_BUSES):
        if i == REF_BUS:
            bus_type = "REF"
        elif i in PV_BUSES:
            bus_type = "PV"
        else:
            bus_type = "PQ"

        print(f"{i + 1:^4}  {bus_type:^4}  "
            f"{voltage[i]:^13.3f}  {voltage[i] - MATPOWER_VOLTAGE[i]:^23.3f}  "
            f"{math.degrees(Angle[i]):^11.3f}  "
            f"{math.degrees(Angle[i]) - MATPOWER_ANGLE_DEGREE[i]:^21.3f}  "
            f"{p_cal[i] * BASE_MVA:^8.3f}  {p_cal[i] * BASE_MVA - MATPOWER_P_INJECT[i]:^21.3f}  "
            f"{q_cal[i] * BASE_MVA:^10.3f}  {q_cal[i] * BASE_MVA - MATPOWER_Q_INJECT[i]:^23.3f}")
        
        

if __name__ == "__main__":
    voltage = VOLTAGE_INITIAL[:]
    angle = ANGLE_INITIAL[:]

    newton(voltage, angle)