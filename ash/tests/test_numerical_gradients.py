from ash import *
import numpy as np

def test_numerical_gradients():
    #Create H2O fragment
    coords="""
    O       -1.377626260      0.000000000     -1.740199718
    H       -1.377626260      0.759337000     -1.144156718
    H       -1.377626260     -0.759337000     -1.144156718
    """
    H2O=Fragment(coordsstring=coords, charge=0, mult=1)
    
    #Defining ORCA-related variables
    orcasimpleinput="! BP86 def2-SVP def2/J extremescf defgrid3"
    ORCAcalc = ORCATheory(orcasimpleinput=orcasimpleinput)
    
    numerical_1point = NumGradclass (theory=ORCAcalc,npoint=1,printlevel=3)
    numerical_2point = NumGradclass (theory=ORCAcalc,npoint=2,printlevel=3)
    numerical_4point = NumGradclass (theory=ORCAcalc,npoint=4,printlevel=3)
    
    #get the analytical gradient as reference
    result_analyt = Singlepoint(theory=ORCAcalc, fragment=H2O, Grad=True)
    grad_analyt = result_analyt.gradient
    
    result_1point = Singlepoint(theory=numerical_1point, fragment=H2O, Grad=True)
    grad_num_1p = result_1point.gradient
    
    assert np.allclose(grad_num_1p,grad_analyt,atol=5.e-3)
    assert not np.allclose(grad_num_1p,grad_analyt,atol=1.e-3)
    
    result_2point = Singlepoint(theory=numerical_2point, fragment=H2O, Grad=True)
    grad_num_2p = result_2point.gradient
    
    assert np.allclose(grad_num_2p,grad_analyt,atol=5.e-6)
    assert not np.allclose(grad_num_2p,grad_analyt,atol=1.e-6)
    
    result_4point = Singlepoint(theory=numerical_4point, fragment=H2O, Grad=True)
    grad_num_4p = result_4point.gradient
    
    assert np.allclose(grad_num_4p,grad_analyt,atol=1.e-10)
