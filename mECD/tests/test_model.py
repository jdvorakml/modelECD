import mECD.model.model as model

def test_delta_int():

    eps = 1e-10
    e = 0.2
    alpha = 1.5
    beta = 1.2
    delta = -0.86507209576533384
    value1 = model.delta_int(e, alpha, beta)
    result1 = abs(value1 -delta) < eps
    
    e = -0.5
    alpha = 0.5
    beta = 0.7
    delta = -0.84876210183880074
    value2= model.delta_int(e, alpha, beta)
    result2 = abs(value2 -delta) < eps

    e = -8.0
    alpha = 0.25
    beta = 5.1
    delta = -1.4353452317504723e-2
    value3= model.pydelta_int(e, alpha, beta)
    result3 = abs(value3 -delta) < eps


    assert (result1 and result2 and result3) == True
