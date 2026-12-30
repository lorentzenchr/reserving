"""Reproduce published results: Mack (1993, 1999), England and Verrall (2002), R.

Two kinds of reference values are used:

- Numbers as printed in the papers. They are compared at printed precision.
- Numbers of the R package ChainLadder, version 0.2.21, at full precision. The
  R code that produced them is given as comment above the values. Factor
  `f[k]`, `sigma[k]` and `f.se[k]` of R develop lag k to lag k + 1, so they
  belong to the row `dev = k + 1` of `factors_`.
"""

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose

from reserving import ChainLadder, Tail
from reserving.datasets import load_mortgage, load_taylor_ashe

from ._helpers import assert_rounds_to, mack_1993, random_triangle, to_array

RTOL = 1e-10


# ----------------------------------------------------------------------------
# Mack (1993), first example: the triangle of Taylor and Ashe
# ----------------------------------------------------------------------------
def test_mack_1993_taylor_ashe_parameters(taylor_ashe):
    """Factors and sigma^2 as printed on p. 217 f. of Mack (1993)."""
    cl = ChainLadder().fit(*taylor_ashe)
    assert cl.factors_["dev"].to_list() == list(range(2, 11))
    assert_rounds_to(
        cl.factors_["f"],
        ["3.49", "1.75", "1.46", "1.174", "1.104", "1.086", "1.054", "1.077", "1.018"],
    )
    # The paper prints 0.477 for the last value. This is a misprint of 0.447: The
    # value is extrapolated as min(0.447^2 / 1.15, 0.447, 1.15) = 0.447, and only
    # 0.447 gives the 80% standard error of Table 3 for i = 2.
    assert_rounds_to(
        cl.factors_["sigma"] ** 2 / 1000,
        ["160", "37.7", "42.0", "15.2", "13.7", "8.19", "0.447", "1.15", "0.447"],
    )


def test_mack_1993_taylor_ashe_reserves(taylor_ashe):
    """Reserves of Table 2 and standard errors of Table 3 of Mack (1993)."""
    cl = ChainLadder().fit(*taylor_ashe)
    result = cl.predict_ultimate(return_std=True).filter(pl.col("origin") >= 2)
    total = cl.predict_ultimate(total=True, return_std=True)

    # Table 2, column "chain ladder", in 1000s, i = 2, ..., 10 and overall.
    assert_rounds_to(
        result["reserve"] / 1000,
        ["95", "470", "710", "985", "1419", "2178", "3920", "4279", "4626"],
    )
    assert_rounds_to(total["reserve"] / 1000, ["18681"])
    # Table 3, column "chain ladder", standard error in % of the reserve.
    assert_rounds_to(
        result["std"] / result["reserve"] * 100,
        ["80", "26", "19", "27", "29", "26", "22", "23", "29"],
    )
    assert_rounds_to(total["std"] / total["reserve"] * 100, ["13"])


# ----------------------------------------------------------------------------
# Mack (1993), second example: mortgage guarantee business
# ----------------------------------------------------------------------------
def test_mack_1993_mortgage_parameters(mortgage):
    """Factors and sigma^2 as printed on p. 221 of Mack (1993)."""
    cl = ChainLadder().fit(*mortgage)
    assert cl.factors_["dev"].to_list() == list(range(2, 10))
    assert_rounds_to(
        cl.factors_["f"],
        ["11.1", "4.09", "1.71", "1.28", "1.14", "1.069", "1.026", "1.023"],
    )
    assert_rounds_to(
        cl.factors_["sigma"] ** 2 / 1000,
        ["1787", "977", "194", "42.8", "27.0", "5.57", "1.26", "0.285"],
    )


def test_mack_1993_mortgage_reserves(mortgage):
    """Reserves of Table 5 and standard errors of Table 6 of Mack (1993)."""
    cl = ChainLadder().fit(*mortgage)
    result = cl.predict_ultimate(return_std=True).filter(pl.col("origin") >= 2)
    total = cl.predict_ultimate(total=True, return_std=True)

    # Table 5, column "chain ladder", in 1000s, i = 2, ..., 9 and overall.
    assert_rounds_to(
        result["reserve"] / 1000,
        ["93", "265", "834", "1568", "3696", "3487", "2956", "1647"],
    )
    assert_rounds_to(total["reserve"] / 1000, ["14547"])
    # Table 6, column "chain ladder", standard error in % of the reserve.
    assert_rounds_to(
        result["std"] / result["reserve"] * 100,
        ["65", "53", "38", "38", "28", "37", "61", "133"],
    )
    assert_rounds_to(total["std"] / total["reserve"] * 100, ["26"])


# ----------------------------------------------------------------------------
# Mack (1999): mortgage guarantee business with a tail factor
# ----------------------------------------------------------------------------
@pytest.fixture
def mack_1999(mortgage):
    """The example of Mack (1999): tail 1.05 with s.e. 0.02 and sigma 71.0."""
    return ChainLadder(tail=Tail(1.05, se=0.02, sigma=71.0)).fit(*mortgage)


def test_mack_1999_table_1(mack_1999):
    """Parameter estimates of Table 1 of Mack (1999), k = 1, ..., 8 and ult."""
    factors = mack_1999.factors_
    assert factors["dev"].to_list() == list(range(2, 11))
    assert factors["source"].to_list() == ["estimated"] * 8 + ["tail"]
    assert_rounds_to(
        factors["f"],
        ["11.10", "4.092", "1.708", "1.276", "1.139", "1.069", "1.026", "1.023"]
        + ["1.05"],
    )
    assert_rounds_to(
        factors["se"],
        ["2.24", "0.517", "0.122", "0.051", "0.042", "0.023", "0.015", "0.012"]
        + ["0.02"],
    )
    assert_rounds_to(
        factors["sigma"],
        ["1337", "988.5", "440.1", "207.0", "164.2", "74.60", "35.49", "16.89"]
        + ["71.0"],
    )
    # Row s.e.(F_3k) = sigma_k / sqrt(C_3k): the random error of the individual
    # development factor of accident year i = 3, with predicted C_3k for future k.
    development = mack_1999.predict_development().filter(pl.col("origin") == 3)
    previous = development.filter(pl.col("dev") <= 9)["cumulative"]
    assert_rounds_to(
        factors["sigma"] / previous.sqrt(),
        ["7.38", "1.89", "0.357", "0.116", "0.078", "0.033", "0.015", "0.007"]
        + ["0.03"],
    )


def test_mack_1999_table_2(mack_1999):
    """Ultimate claims and their standard errors of Table 2 of Mack (1999)."""
    development = mack_1999.predict_development(return_std=True)
    last_lag = development.filter(pl.col("dev") == 9)
    ultimate = mack_1999.predict_ultimate(return_std=True)
    total = mack_1999.predict_ultimate(total=True, return_std=True)

    # All amounts in 1000s, i = 1, ..., 9.
    # The paper prints 4219 for i = 2 and 7698 for i = 4 in row C_i9. These are
    # misprints of 4209 and 7688: Row C_i,ult is exactly 5% higher than row C_i9,
    # and 4420 / 1.05 = 4209.5, 8073 / 1.05 = 7688.6. Table 5 of Mack (1993)
    # agrees with the corrected values as well.
    assert_rounds_to(
        last_lag["cumulative"] / 1000,
        ["1950", "4209", "5608", "7688", "7216", "9563", "5442", "3241", "1660"],
    )
    assert_rounds_to(
        ultimate["ultimate"] / 1000,
        ["2048", "4420", "5888", "8073", "7577", "10041", "5714", "3403", "1743"],
    )
    assert_rounds_to(
        last_lag["std"] / 1000,
        ["0", "61", "140", "319", "596", "1038", "1298", "1806", "2182"],
    )
    assert_rounds_to(
        ultimate["std"] / 1000,
        ["107", "180", "250", "418", "670", "1128", "1377", "1902", "2293"],
    )
    # Recursive formula for the total reserve, p. 366.
    assert_rounds_to(total["std"] / 1000, ["4054"])
    # The paper prints 48906 for the total ultimate. This is 1.05 times the sum
    # of the rounded values of row C_i9, 1.05 * 46577 = 48905.85. The exact value
    # is 48905.31.
    assert_allclose(total["ultimate"] / 1000, 48906, atol=1)


# ----------------------------------------------------------------------------
# England and Verrall (2002): the RAA triangle
# Years 1 to 10 of the paper are the accident years 1981 to 1990 of the data.
# ----------------------------------------------------------------------------
def test_england_verrall_2002_table_1(raa):
    """Development factors and reserves of Table 1, "ignoring any tail factor"."""
    cl = ChainLadder().fit(*raa)
    assert_rounds_to(
        cl.factors_["f"],
        ["2.999", "1.624", "1.271", "1.172", "1.113", "1.042", "1.033", "1.017"]
        + ["1.009"],
    )
    assert_rounds_to(
        cl.predict_ultimate()["reserve"],
        ["0", "154", "617", "1636", "2747", "3649", "5435", "10907", "10650"]
        + ["16339"],
    )
    assert_rounds_to(cl.predict_ultimate(total=True)["reserve"], ["52135"])


def test_england_verrall_2002_tables_12_and_13(raa):
    """Mack's model: factors, sigma^2 and prediction errors of Tables 12 and 13."""
    cl = ChainLadder().fit(*raa)
    # Table 12, j = 2, ..., 10. The paper prints no sigma^2 for j = 10, which
    # has a single link ratio. Table 13 uses "the value given in Mack (1994b)",
    # sigma_10^2 = sigma_8^2. This is what the rule of Mack (1993) gives here,
    # min(7.9^2 / 1.3, 1.3, 7.9) = 1.3.
    assert cl.factors_["dev"].to_list() == list(range(2, 11))
    assert_rounds_to(
        cl.factors_["sigma"] ** 2,
        ["27883.5", "1108.5", "691.4", "61.2", "119.4", "40.8", "1.3", "7.9", "1.3"],
    )
    result = cl.predict_ultimate(return_std=True).filter(pl.col("origin") >= 1982)
    total = cl.predict_ultimate(total=True, return_std=True)
    # Table 13, years 2, ..., 10 and overall: prediction error, also in % of
    # the reserve.
    assert_rounds_to(
        result["std"],
        ["206", "623", "747", "1469", "2002", "2209", "5358", "6333", "24566"],
    )
    assert_rounds_to(
        result["std"] / result["reserve"] * 100,
        ["134", "101", "46", "53", "55", "41", "49", "59", "150"],
    )
    assert_rounds_to(total["std"], ["26909"])
    assert_rounds_to(total["std"] / total["reserve"] * 100, ["52"])


def test_england_verrall_2002_table_14(raa):
    """Mack's model with sigma_10^2 = sigma_9^2, set with the parameter `factors`."""
    X, y = raa
    estimated = ChainLadder().fit(X, y).factors_
    sigma_9 = estimated.filter(dev=9)["sigma"].item()
    selected = estimated.with_columns(
        sigma=pl.when(pl.col("dev") == 10).then(sigma_9).otherwise("sigma")
    ).with_columns(se=pl.col("sigma") / pl.col("volume").sqrt())
    cl = ChainLadder(factors=selected).fit(X, y)

    result = cl.predict_ultimate(return_std=True).filter(pl.col("origin") >= 1982)
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_rounds_to(
        result["reserve"],
        ["154", "617", "1636", "2747", "3649", "5435", "10907", "10650", "16339"],
    )
    assert_rounds_to(
        result["std"],
        ["500", "863", "1014", "1623", "2065", "2259", "5391", "6348", "24571"],
    )
    assert_rounds_to(
        result["std"] / result["reserve"] * 100,
        ["324", "140", "62", "59", "57", "42", "49", "60", "150"],
    )
    assert_rounds_to(total["std"], ["27172"])
    assert_rounds_to(total["std"] / total["reserve"] * 100, ["52"])


# ----------------------------------------------------------------------------
# R package ChainLadder at full precision
# ----------------------------------------------------------------------------
def assert_matches_r(
    cl,
    *,
    f,
    sigma,
    f_se,
    ultimate,
    mack_se,
    total_mack_se,
    total_process_risk,
    total_parameter_risk,
    process_risk=None,
    parameter_risk=None,
):
    factors = cl.factors_
    assert_allclose(factors["f"], f, rtol=RTOL)
    assert_allclose(factors["sigma"], sigma, rtol=RTOL)
    assert_allclose(factors["se"], f_se, rtol=RTOL)
    result = cl.predict_ultimate(return_std=True)
    assert_allclose(result["ultimate"], ultimate, rtol=RTOL)
    assert_allclose(result["std"], mack_se, rtol=RTOL, atol=1e-6)
    if process_risk is not None:
        assert_allclose(result["std_process"], process_risk, rtol=RTOL, atol=1e-6)
    if parameter_risk is not None:
        assert_allclose(result["std_parameter"], parameter_risk, rtol=RTOL, atol=1e-6)
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_allclose(total["ultimate"], np.sum(ultimate), rtol=RTOL)
    assert_allclose(total["std"], total_mack_se, rtol=RTOL)
    assert_allclose(total["std_process"], total_process_risk, rtol=RTOL)
    assert_allclose(total["std_parameter"], total_parameter_risk, rtol=RTOL)


def test_r_taylor_ashe(taylor_ashe):
    # library(ChainLadder)
    # options(digits = 16)
    # m <- MackChainLadder(GenIns, est.sigma = "Mack")
    # m$f[1:9]; m$sigma; m$f.se
    # m$FullTriangle[, 10]; m$Mack.S.E[, 10]; m$Total.Mack.S.E
    # m$Mack.ProcessRisk[, 10]; m$Mack.ParameterRisk[, 10]
    # m$Total.ProcessRisk[10]; m$Total.ParameterRisk[10]
    cl = ChainLadder().fit(*taylor_ashe)
    assert_matches_r(
        cl,
        f=[
            3.490606547932287,
            1.747332642100490,
            1.457412836018236,
            1.173851709399786,
            1.103823532244344,
            1.086269364436394,
            1.053874355504813,
            1.076555178352938,
            1.017724725219544,
        ],
        sigma=[
            400.35025600152534,
            194.25976178302193,
            204.85412619086796,
            123.21892176519178,
            117.18073174365712,
            90.47525418593548,
            21.13330428743604,
            33.87279097489090,
            21.13330428743604,
        ],
        f_se=[
            0.219477243442010861,
            0.060672859070156571,
            0.052808955270658875,
            0.028688326787999686,
            0.027647994843173863,
            0.022650719027824531,
            0.005920108130169099,
            0.011604405647122862,
            0.010793662214879709,
        ],
        ultimate=[
            3901463.000000000,
            5433718.814548790,
            5378826.290064240,
            5297905.820825461,
            4858199.639049735,
            5111171.457661659,
            5660770.620135543,
            6784799.011952496,
            5642266.263261641,
            4969824.694424726,
        ],
        mack_se=[
            0.00000000000,
            75535.04075748926,
            121698.56164542359,
            133548.85301207879,
            261406.44934268529,
            411009.70388105372,
            558316.85807119042,
            875327.51191135927,
            971257.80646994244,
            1363154.91173230717,
        ],
        total_mack_se=2447094.860834667,
        process_risk=[
            0.00000000000,
            48831.58530520271,
            90524.38544231132,
            102622.01594871144,
            227879.86436016852,
            366582.07866889011,
            500202.46132112900,
            785740.55313301506,
            895570.40153470065,
            1284881.66599478037,
        ],
        parameter_risk=[
            0.00000000000,
            57628.28002653103,
            81338.03259765272,
            85463.54768826440,
            128078.48834656461,
            185867.03925975456,
            248022.60319327802,
            385759.03913084691,
            375892.78062205343,
            455269.60997895687,
        ],
        total_process_risk=1878291.7979074917,
        total_parameter_risk=1568532.1736696637,
    )


def test_r_taylor_ashe_development(taylor_ashe):
    """Every cell of an origin period, not only the ultimate."""
    # library(ChainLadder)
    # options(digits = 16)
    # m <- MackChainLadder(GenIns, est.sigma = "Mack")
    # m$FullTriangle[10, ]; m$Mack.S.E[10, ]; m$Mack.S.E[5, ]
    # m$Mack.ProcessRisk[10, ]; m$Mack.ParameterRisk[10, ]
    # m$Mack.ProcessRisk[5, 7:10]; m$Mack.ParameterRisk[5, 7:10]
    cl = ChainLadder().fit(*taylor_ashe)
    development = cl.predict_development(return_std=True)
    origin_10 = development.filter(pl.col("origin") == 10)
    assert_allclose(
        origin_10["cumulative"],
        [
            344014.000000000,
            1200817.520980378,
            2098227.651615204,
            3057983.912352398,
            3589619.642831909,
            3962306.633564398,
            4304132.308544106,
            4536014.662674361,
            4883270.074186940,
            4969824.694424726,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        origin_10["std"],
        [
            0.0000000000,
            246656.4746700215,
            486185.5489518495,
            776148.2757441791,
            940317.7912306682,
            1066053.2741136160,
            1175373.1758741788,
            1239733.2307087556,
            1337625.6624915665,
            1363154.9117323072,
        ],
        rtol=RTOL,
    )
    origin_5 = development.filter(pl.col("origin") == 5)
    assert_allclose(
        origin_5["std"],
        [0, 0, 0, 0, 0, 0]
        + [198502.3111525617, 215087.7343366968, 247694.1842649126]
        + [261406.4493426853],
        rtol=RTOL,
    )
    assert_allclose(
        origin_10["std_process"],
        [
            0.0000000000,
            234816.2613148251,
            462236.8494643570,
            736127.5218055021,
            890564.8461170376,
            1007785.2946784128,
            1109441.3867243291,
            1170033.5857260297,
            1261669.9360483328,
            1284881.6659947804,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        origin_10["std_parameter"],
        [
            0.00000000000,
            75503.24442545992,
            150709.93002080740,
            246013.04351833122,
            301814.18681940687,
            347618.15700320527,
            388126.15473290486,
            409829.10047562269,
            444332.51673470635,
            455269.60997895687,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        origin_5["std_process"],
        [0, 0, 0, 0, 0, 0]
        + [178061.89726966055, 192596.65119485682, 219266.57650097148]
        + [227879.86436016852],
        rtol=RTOL,
    )
    assert_allclose(
        origin_5["std_parameter"],
        [0, 0, 0, 0, 0, 0]
        + [87733.279168382054, 95756.270868388063, 115215.35205086214]
        + [128078.48834656461],
        rtol=RTOL,
    )


def test_r_taylor_ashe_alpha_0(taylor_ashe):
    # library(ChainLadder)
    # options(digits = 16)
    # m <- MackChainLadder(GenIns, est.sigma = "Mack", alpha = 0)
    # m$f[1:9]; m$sigma; m$f.se
    # m$FullTriangle[, 10]; m$Mack.S.E[, 10]; m$Total.Mack.S.E
    # m$Total.ProcessRisk[10]; m$Total.ParameterRisk[10]
    cl = ChainLadder(alpha=0).fit(*taylor_ashe)
    assert_matches_r(
        cl,
        f=[
            3.566142851769376,
            1.745556664189369,
            1.451960761101940,
            1.180983798804544,
            1.111246871564987,
            1.084817721219457,
            1.052739499649782,
            1.074752703357974,
            1.017724725219544,
        ],
        sigma=[
            0.66847385012210447,
            0.16914245602310798,
            0.14236379390101231,
            0.06786088420760571,
            0.06547640579908337,
            0.04544758203626752,
            0.01083588062306971,
            0.01660789851428834,
            0.01083588062306971,
        ],
        f_se=[
            0.222824616707368139,
            0.059800888820243515,
            0.053808456337390349,
            0.027704089967121193,
            0.029281938857822366,
            0.022723791018133762,
            0.006256098594635949,
            0.011743557660711274,
            0.010835880623069713,
        ],
        ultimate=[
            3901463.000000000,
            5433718.814548790,
            5369820.527902628,
            5283340.089666161,
            4838368.371001493,
            5124540.453248155,
            5710060.847986357,
            6818274.089922173,
            5664341.214979825,
            5097235.941125254,
        ],
        mack_se=[
            0.00000000000,
            81817.46977357769,
            129868.19151200191,
            142372.82581498596,
            261454.34439520608,
            431380.85564169026,
            597193.71190315951,
            1009595.85568234907,
            1020971.33155186079,
            1363261.53932032594,
        ],
        total_mack_se=2547153.726793874,
        total_process_risk=1980739.4681018074,
        total_parameter_risk=1601456.6080364739,
    )


def test_r_taylor_ashe_alpha_2(taylor_ashe):
    # library(ChainLadder)
    # options(digits = 16)
    # m <- MackChainLadder(GenIns, est.sigma = "Mack", alpha = 2)
    # m$f[1:9]; m$sigma; m$f.se
    # m$FullTriangle[, 10]; m$Mack.S.E[, 10]; m$Total.Mack.S.E
    # m$Total.ProcessRisk[10]; m$Total.ParameterRisk[10]
    cl = ChainLadder(alpha=2).fit(*taylor_ashe)
    assert_matches_r(
        cl,
        f=[
            3.417827557672439,
            1.749005984926668,
            1.461852240239016,
            1.166857282718144,
            1.097481289102778,
            1.087340870294303,
            1.054868152294396,
            1.078274682429145,
            1.017724725219544,
        ],
        sigma=[
            240301.34694767985,
            224127.12018000457,
            295710.06553272344,
            224255.09829380372,
            209695.98402217875,
            180922.87569208618,
            40907.62634847334,
            68285.90118480846,
            40907.62634847334,
        ],
        f_se=[
            0.214788084199801554,
            0.061630855290421789,
            0.051790132258764270,
            0.029430319188421726,
            0.025875013772927835,
            0.022566040142916282,
            0.005513730024892648,
            0.011202982190143833,
            0.010671048984671597,
        ],
        ultimate=[
            3901463.000000000,
            5433718.814548790,
            5387417.502030843,
            5311371.655298874,
            4875352.212256124,
            5099746.221262764,
            5614462.384823936,
            6749793.612847455,
            5618531.101693656,
            4845733.549286440,
        ],
        mack_se=[
            0.00000000000,
            70138.64320924097,
            113256.97410217774,
            124241.12261161994,
            261624.98372673334,
            392535.53838228836,
            526210.64576950937,
            766486.89828589757,
            928395.54862379096,
            1378460.14283620357,
        ],
        total_mack_se=2370623.330547408,
        total_process_risk=1812021.6042358044,
        total_parameter_risk=1528539.3946897106,
    )


def test_r_taylor_ashe_weights(taylor_ashe):
    """Excluded links and links with other weights than 1."""
    # library(ChainLadder)
    # options(digits = 16)
    # # w[i, k] is the weight of the link of origin i from lag k to lag k + 1.
    # w <- matrix(1, 10, 10)
    # w[1, 1] <- 0; w[3, 2] <- 0; w[2, 4] <- 0; w[4, 1] <- 2.5; w[5, 3] <- 0.5
    # m <- MackChainLadder(GenIns, weights = w, est.sigma = "Mack")
    # m$f[1:9]; m$sigma; m$f.se
    # m$FullTriangle[, 10]; m$Mack.S.E[, 10]; m$Total.Mack.S.E
    # m$Total.ProcessRisk[10]; m$Total.ParameterRisk[10]
    X, y = taylor_ashe
    # Here, the weight of a link sits on the cell that the link leads to.
    weights = {(1, 2): 0.0, (3, 3): 0.0, (2, 5): 0.0, (4, 2): 2.5, (5, 4): 0.5}
    sample_weight = [weights.get(cell, 1.0) for cell in X.iter_rows()]
    cl = ChainLadder().fit(X, y, sample_weight=sample_weight)
    assert cl.factors_["n_links"].to_list() == [8, 7, 7, 5, 5, 4, 3, 2, 1]
    assert_matches_r(
        cl,
        f=[
            3.672909544206193,
            1.751748727500554,
            1.464708443111621,
            1.182943500695519,
            1.103823532244344,
            1.086269364436394,
            1.053874355504813,
            1.076555178352938,
            1.017724725219544,
        ],
        sigma=[
            487.80864547131705,
            209.27336568373289,
            200.52705403602624,
            131.38719268309742,
            117.18073174365712,
            90.47525418593548,
            21.13330428743604,
            33.87279097489090,
            21.13330428743604,
        ],
        f_se=[
            0.263183479970740930,
            0.069917448673429888,
            0.053624378755597044,
            0.033817703598508685,
            0.027647994843173863,
            0.022650719027824531,
            0.005920108130169099,
            0.011604405647122862,
            0.010793662214879709,
        ],
        ultimate=[
            3901463.000000000,
            5433718.814548790,
            5378826.290064240,
            5297905.820825461,
            4858199.639049735,
            5111171.457661659,
            5704614.782595898,
            6871575.894791708,
            5728872.517953092,
            5309651.103570444,
        ],
        mack_se=[
            0.00000000000,
            75535.04075748926,
            121698.56164542359,
            133548.85301207879,
            261406.44934268529,
            411009.70388105372,
            578680.19569148286,
            890384.71739991731,
            1016875.36694764439,
            1592916.59425200662,
        ],
        total_mack_se=2646514.674275532,
        total_process_risk=2053843.0433747836,
        total_parameter_risk=1669062.2140401877,
    )


def test_r_mortgage(mortgage):
    # library(ChainLadder)
    # options(digits = 16)
    # m <- MackChainLadder(Mortgage, est.sigma = "Mack")
    # m$f[1:8]; m$sigma; m$f.se
    # m$FullTriangle[, 9]; m$Mack.S.E[, 9]; m$Total.Mack.S.E
    # m$Total.ProcessRisk[9]; m$Total.ParameterRisk[9]
    cl = ChainLadder().fit(*mortgage)
    assert_matches_r(
        cl,
        f=[
            11.104258848778620,
            4.092273479647304,
            1.707913126257663,
            1.275919937251128,
            1.138912444858347,
            1.068696746463381,
            1.026334862340763,
            1.022682935015407,
        ],
        sigma=[
            1336.96846716985783,
            988.47642645758901,
            440.13971098180184,
            206.98511051455401,
            164.19978360658004,
            74.60176287121187,
            35.49315668681265,
            16.88652014523326,
        ],
        f_se=[
            2.24376318264007724,
            0.51681800994445881,
            0.12200144204423294,
            0.05117007507194418,
            0.04207691891451121,
            0.02303354079565654,
            0.01465199373613440,
            0.01222873880980557,
        ],
        ultimate=[
            1950105.000000000,
            4209117.516619014,
            5607658.152568718,
            7688163.217636676,
            7216271.974577976,
            9562602.035502173,
            5442090.754057393,
            3240566.678928428,
            1659912.814579090,
        ],
        mack_se=[
            0.00000000000,
            60883.43299281235,
            139670.26975948858,
            319019.64836850052,
            596210.28649950598,
            1037861.75656197080,
            1298251.31074377708,
            1806031.70028271270,
            2182258.42584926356,
        ],
        total_mack_se=3728870.241257795,
        total_process_risk=3168803.6425270494,
        total_parameter_risk=1965491.4782937295,
    )


def test_r_mortgage_tail(mortgage):
    # library(ChainLadder)
    # options(digits = 16)
    # m <- MackChainLadder(
    #   Mortgage, tail = 1.05, tail.sigma = 71, tail.se = 0.02, est.sigma = "Mack"
    # )
    # m$f; m$sigma; m$f.se
    # m$FullTriangle[, 10]; m$Mack.S.E[, 10]; m$Total.Mack.S.E
    # m$Mack.ProcessRisk[, 10]; m$Mack.ParameterRisk[, 10]
    # m$Total.ProcessRisk[10]; m$Total.ParameterRisk[10]
    cl = ChainLadder(tail=Tail(1.05, se=0.02, sigma=71)).fit(*mortgage)
    assert_matches_r(
        cl,
        f=[
            11.104258848778620,
            4.092273479647304,
            1.707913126257663,
            1.275919937251128,
            1.138912444858347,
            1.068696746463381,
            1.026334862340763,
            1.022682935015407,
            1.050000000000000,
        ],
        sigma=[
            1336.96846716985783,
            988.47642645758901,
            440.13971098180184,
            206.98511051455401,
            164.19978360658004,
            74.60176287121187,
            35.49315668681265,
            16.88652014523326,
            71.00000000000000,
        ],
        f_se=[
            2.24376318264007724,
            0.51681800994445881,
            0.12200144204423294,
            0.05117007507194418,
            0.04207691891451121,
            0.02303354079565654,
            0.01465199373613440,
            0.01222873880980557,
            0.02000000000000000,
        ],
        ultimate=[
            2047610.250000000,
            4419573.392449965,
            5888041.060197155,
            8072571.378518510,
            7577085.573306875,
            10040732.137277283,
            5714195.291760263,
            3402595.012874850,
            1742908.455308045,
        ],
        mack_se=[
            106544.0899787970,
            179976.5766539685,
            249707.5667061792,
            417857.0278627679,
            670156.0285285839,
            1127984.0605293794,
            1377496.2336785935,
            1901740.2910264716,
            2293436.8086392060,
        ],
        total_mack_se=4053667.668029428,
        # The oldest origin period has the process and the parameter error of
        # the tail: 71 * sqrt(1950105) and 0.02 * 1950105.
        process_risk=[
            99148.77359302031,
            150040.28121649809,
            194300.70002980571,
            313194.53885363921,
            550760.14094640664,
            924240.77289261005,
            1263115.79081199109,
            1823421.07920237584,
            2249282.93612153921,
        ],
        parameter_risk=[
            39002.10000000000,
            99395.58419042564,
            156847.39984535411,
            276611.05647924164,
            381801.47946007032,
            646627.43100739061,
            549576.53952848900,
            540140.44695235684,
            447860.09924266895,
        ],
        total_process_risk=3362341.9733023094,
        total_parameter_risk=2264261.0311968611,
    )


def test_r_raa_link_from_zero_alpha_2(raa):
    """A link from zero is an observation of sigma for alpha = 2, as in R.

    For other values of alpha, R fails on a previous value of zero.
    """
    # library(ChainLadder)
    # options(digits = 16)
    # tri <- RAA
    # tri["1984", "1"] <- 0
    # m <- MackChainLadder(tri, alpha = 2, est.sigma = "Mack")
    # m$f[1]; m$sigma[1]; m$f.se[1]
    # m$FullTriangle[, 10]; m$Mack.S.E[, 10]; m$Total.Mack.S.E
    X, y = raa
    is_cell = (pl.col("origin") == 1984) & (pl.col("dev") == 1)
    claims = X.select(y=pl.when(is_cell).then(0.0).otherwise(y))["y"]
    with pytest.warns(UserWarning, match="1 link.s. start from a value of zero"):
        cl = ChainLadder(alpha=2).fit(X, claims)
    lag_2 = cl.factors_.filter(dev=2).row(0, named=True)
    assert_allclose(lag_2["f"], 2.32380267860448, rtol=RTOL)
    assert_allclose(lag_2["sigma"], 5543.294650361466, rtol=RTOL)
    assert_allclose(lag_2["se"], 0.7672995539280987, rtol=RTOL)
    result = cl.predict_ultimate(return_std=True)
    assert_allclose(
        result["ultimate"],
        [
            18834.00000000000,
            16857.95391705069,
            24058.54834577462,
            28643.93706345010,
            28828.27566669398,
            19195.97778551369,
            17326.90052930443,
            23263.09571907037,
            15017.56613233766,
            13344.63132796524,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        result["std"],
        [
            0.0000000000000,
            208.7574515355907,
            572.0110596912473,
            662.2340051920444,
            1218.3191658358016,
            2155.9431085252727,
            2432.2756068309800,
            4354.7834776312620,
            6078.9875407752806,
            17146.0433990808669,
        ],
        rtol=RTOL,
        atol=1e-6,
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_allclose(total["std"], 19749.95653335288, rtol=RTOL)


def test_r_raa_unknown_value(raa):
    """A value that is unknown leaves out both links of its cell, as NA in R.

    This holds for a cell before the latest diagonal. For an NA on the latest
    diagonal, R fills in the cell and takes it as observed in its standard
    errors, so it is no reference there.
    """
    # library(ChainLadder)
    # options(digits = 16)
    # tri <- RAA
    # tri["1984", "3"] <- NA
    # m <- MackChainLadder(tri, est.sigma = "Mack")
    # m$f[1:9]; m$sigma; m$f.se
    # summary(m)$ByOrigin[, c("Ultimate", "Mack.S.E")]; summary(m)$Totals
    X, y = raa
    is_cell = (pl.col("origin") == 1984) & (pl.col("dev") == 3)
    claims = X.select(y=pl.when(is_cell).then(None).otherwise(y))["y"]
    with pytest.warns(UserWarning, match="y contains null"):
        cl = ChainLadder().fit(X, claims)
    assert_allclose(
        cl.factors_["f"],
        [
            2.999358651335380,
            1.685221441378315,
            1.252985726769590,
            1.171674633088375,
            1.113384886206463,
            1.041934637911011,
            1.033263553789384,
            1.016936481007563,
            1.009216589861751,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        cl.factors_["sigma"],
        [
            166.983470421606768,
            33.663283133250118,
            28.393027470894097,
            7.824959769253864,
            10.928817593449642,
            6.389042391868170,
            1.159062321717220,
            2.807704349568894,
            1.159062321717220,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        cl.factors_["se"],
        [
            1.130203277365307901,
            0.152820863012565533,
            0.108357706226793638,
            0.025389927356676143,
            0.035376679187117198,
            0.022577813043635164,
            0.004881917942111372,
            0.015055851311969291,
            0.008484528164682230,
        ],
        rtol=RTOL,
    )
    result = cl.predict_ultimate(return_std=True)
    assert_allclose(
        result["ultimate"],
        [
            18834.00000000000,
            16857.95391705069,
            24083.37092381492,
            28703.14216342091,
            28926.73634342223,
            19501.10318399639,
            17749.30259029520,
            23680.84572267756,
            16420.13385059968,
            18832.71230483367,
        ],
        rtol=RTOL,
    )
    assert_allclose(
        result["std"],
        [
            0.0000000000000,
            206.2200594011143,
            623.3766726319687,
            747.1752250814955,
            1469.4571495894361,
            2001.8569309318559,
            2209.2420936420785,
            5743.2188649544023,
            6623.3625512949939,
            25186.3973526767768,
        ],
        rtol=RTOL,
        atol=1e-6,
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_allclose(total["reserve"], 5.260230100011124e04, rtol=RTOL)
    assert_allclose(total["std"], 2.774648627956945e04, rtol=RTOL)


# ----------------------------------------------------------------------------
# The recursion of Mack (1999) equals the closed formulas of Mack (1993)
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "load", [load_taylor_ashe, load_mortgage, "random_4", "random_9"]
)
def test_recursion_equals_closed_formula(load):
    """Theorem 3 and its Corollary of Mack (1993), implemented independently."""
    if isinstance(load, str):
        n_origins = int(load.removeprefix("random_"))
        df = random_triangle(np.random.default_rng(n_origins), n_origins)
    else:
        df = load()
    expected = mack_1993(to_array(df))

    cl = ChainLadder().fit(df.select("origin", "dev"), df["claims"])
    assert_allclose(cl.factors_["f"], expected["f"], rtol=RTOL)
    assert_allclose(cl.factors_["sigma"], expected["sigma"], rtol=RTOL)
    completed = to_array(cl.predict_development(), value="cumulative")
    assert_allclose(completed, expected["full"], rtol=RTOL)
    result = cl.predict_ultimate(return_std=True)
    assert_allclose(result["std"], expected["se"], rtol=RTOL, atol=1e-9)
    assert_allclose(result["std_process"], expected["process_se"], rtol=RTOL, atol=1e-9)
    assert_allclose(
        result["std_parameter"], expected["parameter_se"], rtol=RTOL, atol=1e-9
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_allclose(total["std"], expected["total_se"], rtol=RTOL)
    assert_allclose(total["std_process"], expected["total_process_se"], rtol=RTOL)
    assert_allclose(total["std_parameter"], expected["total_parameter_se"], rtol=RTOL)
