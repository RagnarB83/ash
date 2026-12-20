import os
import shutil
import numpy as np
import subprocess as sp
import time

import ash.constants
import ash.settings_solvation
import ash.settings_ash
from ash.modules.module_theory import Theory
from ash.functions.functions_general import (
    ashexit, blankline, reverse_lines, print_time_rel, BC, 
    print_line_with_mainheader, print_if_level, print_module_version, grab_version_from_output
)
import ash.modules.module_coords
from ash.modules.module_coords import (
    write_xyzfile,
    elemstonuccharges,
    check_multiplicity,
    check_charge_mult
)
from ash.modules.module_coords_PBC import cell_params_to_vectors, cell_vectors_to_params

# Interface to the preliminary g-xTB implementation (warning: only numerical gradient)
class gxTBTheory(Theory):
    def __init__(self, gxtbdir=None, method=None, printlevel=2, numcores=1):
        super().__init__()
        self.theorynamelabel = "gxtb"
        self.theorytype="QM"
        self.printlevel = printlevel
        self.analytic_hessian=False
        print_line_with_mainheader(f"{self.theorynamelabel}Theory initialization")

        # Check if gxtb in PATH
        if gxtbdir is None:
            print(BC.WARNING, "No gxtbdir argument passed to gxTBTheory. Attempting to find gxtbdir variable inside settings_ash", BC.END)
            try:
                print("settings_ash.settings_dict:", ash.settings_ash.settings_dict)
                self.gxtbdir=ash.settings_ash.settings_dict["gxtbdir"]
            except:
                print(BC.WARNING,"Found no gxtbdir variable in ash.settings_ash module either.",BC.END)
                try:
                    self.gxtbdir = os.path.dirname(shutil.which('gxtb'))
                    print(
                        BC.OKGREEN,
                        "Found gxtb in path. Setting gxtbdir to:",
                        self.gxtbdir,
                        BC.END
                    )
                except:
                    print("Found no gxtb executable in path. Exiting... ")
                    ashexit()
        else:
            self.gxtbdir = gxtbdir

        # Setting GXTBHOME
        os.environ['GXTBHOME'] = self.gxtbdir

        print("Warning: Interface is hardcoded to assume that gxtb executable and .gxtb, .eeq and .basisq files are all present in gxtbdir. Make sure these are present. Interface will exit if not.")
        print("gxtbdir has been set to:", self.gxtbdir)
        # Checking if required gxtb files are present in gxtbdir
        from pathlib import Path
        if os.path.isfile(f"{self.gxtbdir}/.gxtb") is False:
            print(f"{self.gxtbdir}/.gxtb file does not exist")
            ashexit()
        if os.path.isfile(f"{self.gxtbdir}/.eeq") is False:
            print(f"{self.gxtbdir}/.eeq file does not exist")
            ashexit()
        if os.path.isfile(f"{self.gxtbdir}/.basisq") is False:
            print(f"{self.gxtbdir}/.basisq file does not exist")
            ashexit()


    def run(self, current_coords=None, current_MM_coords=None, MMcharges=None, qm_elems=None, mm_elems=None,
            elems=None, Grad=False, PC=False, numcores=None, restart=False, label=None,
            charge=None, mult=None):

        module_init_time=time.time()

        #g-xTB does not support point charge embedding ($pcem), so a QM/MM energy would
        #silently come back without embedding while a QM/MM gradient would fail on the
        #missing PC-gradient. Refuse instead.
        if PC is True:
            print(BC.FAIL, "Error. gxTBTheory does not support QM/MM point-charge embedding", BC.END)
            print("g-xTB lists point charge embedding ($pcem) as an unsupported feature.")
            print("Use xTBTheory(runmode='inputfile') instead for an xTB-based QM-region.")
            ashexit()

        numatoms=len(current_coords)
        write_xyzfile(elems, current_coords, "gxtb", printlevel=2, writemode='w', title="title")

        # Writing Charge and Multiplicity to files
        with open(".CHRG", "w") as f:
            f.write(f"{charge}\n")
        with open(".UHF", "w") as f:
            f.write(f"{mult-1}\n")
        command_list=["gxtb", "-c", "gxtb.xyz"]

        if Grad:
            command_list.append("-grad")
        print("Running gtb like this:", command_list)
        with open('gxtb.out', 'w') as ofile:
            sp.run(command_list, env=os.environ, stdout=ofile, stderr=ofile)

        if Grad:
            self.energy, self.gradient = xtbgradientgrab(numatoms)
            print_time_rel(module_init_time, modulename='gxtb run', moduleindex=2)
            return self.energy, self.gradient
        else:
            # Grab energy
            with open("energy") as f:
                for l in f:
                    if '$' not in l:
                        energy = float(l.split()[1])
            self.energy=energy
            print_time_rel(module_init_time, modulename='gxtb run', moduleindex=2)
            return self.energy

# Now supports 2 runmodes: 'library' (fast Python C-API) or 'inputfile'
class xTBTheory:
    def __init__(self, xtbdir=None, xtbmethod='GFN1', runmode='inputfile', numcores=1, printlevel=2, filename='xtb_',
                 maxiter=500, electronic_temp=300, label=None, accuracy=0.1, hardness_PC=1000, solvent=None,
                 use_tblite=False, periodic=False, periodic_cell_dimensions=None, periodic_cell_vectors=None,
                 extraflag=None, grab_charges=False,
                 grab_BOs=False):

        self.theorytype="QM"
        self.theorynamelabel="xTB"
        self.label=label
        self.analytic_hessian=False
        print_line_with_mainheader(f"{self.theorynamelabel}Theory initialization")

        # Hardness of pointcharge. GAM factor. Big number means PC behaviour. 
        # If hardness is set to 'elements', xtb's element-specific hardness is used (see https://xtb-docs.readthedocs.io/en/latest/pcem.html).
        self.hardness=hardness_PC

        # Accuracy (0.1 is quite tight)
        self.accuracy=accuracy

        # Printlevel
        self.printlevel=printlevel

        # Use Tblite library inside xtb or not
        self.use_tblite=use_tblite

        # Passing special extra flag to xtb binary
        self.extraflag=extraflag

        # Grab xTB charges in every run if enabled
        self.grab_charges=grab_charges
        
        # Grab Bond orders (Wiberg BOs) in every run if enabled
        self.grab_BOs=grab_BOs
        self.BOs=None

        self.periodic=periodic
        self.periodic_cell_dimensions=periodic_cell_dimensions
        if self.periodic is True:
            print("Periodic boundary conditions enabled. Will pass periodicity information to xtb")
            if self.use_tblite is False:
                self.use_tblite=True
                print("Warning: PBC requires use of tblite library, enabling use_tblite and continuing.")
            # What information to use
            if periodic_cell_dimensions is None and periodic_cell_vectors is None:
                print("Error: If periodic is True, either periodic_cell_dimensions or periodic_cell_vectors need to be set")
                print("periodic_cell_dimensions: (a,b,c,alpha,beta,gamma) in units of Å and °")
                print("periodic_cell_vectors: 3x3 array in units of Å")
                ashexit()
            elif periodic_cell_dimensions is not None and periodic_cell_vectors is not None:
                print("Error: periodic_cell_dimensions and periodic_cell_vectors can not both be set")
                ashexit()
            elif periodic_cell_dimensions is not None:
                print("periodic_cell_dimensions:", periodic_cell_dimensions)
                # Convert to cell vectors
                self.periodic_cell_vectors = cell_params_to_vectors(periodic_cell_dimensions)
            elif periodic_cell_vectors is not None:
                self.periodic_cell_dimensions = cell_vectors_to_params(periodic_cell_vectors)

        # Controlling output in xtb-library
        if self.printlevel >= 3:
            self.verbosity = "full"  # Full output
        elif self.printlevel == 2:
            self.verbosity = "minimal"  # SCC iterations
        elif self.printlevel <= 1:
            self.verbosity = "muted"  # nothing

        # Label to distinguish different xtb objects
        self.label = label
        self.numcores = numcores
        self.filename = filename
        self.xtbmethod = xtbmethod
        self.maxiter = maxiter
        self.runmode = runmode
        self._version_printed = False

        self.electronic_temp = electronic_temp

        print_line_with_mainheader("xTB INTERFACE")
        print("Runmode:", self.runmode)
        print("xTB method:", self.xtbmethod)
        # Parallelization for both library and inputfile runmode
        print("xTB object numcores:", self.numcores)
        print("Use tblite:", self.use_tblite)
        # NOTE: Setting OMP_NUM_THREADS should be sufficient for performance. MKL handled by xTB
        os.environ["OMP_NUM_THREADS"] = str(self.numcores)
        # os.environ["MKL_NUM_THREADS"] = "1"

        # New library version. interface via conda: xtb-python
        if self.runmode=='library':
            print("Using new library-based xTB interface")
            print("Importing xtb-python library")
            try:
                from xtb.interface import Calculator, Param
            except Exception as e:
                print("Problem importing xTB library. Have you installed : conda install -c conda-forge xtb-python  ?")
                print("pip install typing-extensions  may also be required")
                print("Full error message:", e)
                ashexit(code=9)

            # Creating variable and setting to None. Replaced by run
            self.calcobject = None
            print("xTB method:", self.xtbmethod)

            # Creating solvent object if solvent requested
            if solvent != None:
                from xtb.utils import get_solvent, Solvent
                self.solvent_object = get_solvent(solvent)
                if self.solvent_object == None:
                    print("Unknown solvent. Not found in xtb.utils.get_solvent")
                    ashexit()
            else:
                self.solvent_object=None
        # Inputfile
        elif self.runmode=='inputfile':
            if xtbdir is None:
                print(BC.WARNING, "No xtbdir argument passed to xTBTheory. Attempting to find xtbdir variable inside settings_ash", BC.END)
                try:
                    print("settings_ash.settings_dict:", ash.settings_ash.settings_dict)
                    self.xtbdir=ash.settings_ash.settings_dict["xtbdir"]
                except:
                    print(BC.WARNING,"Found no xtbdir variable in ash.settings_ash module either.",BC.END)
                    try:
                        self.xtbdir = os.path.dirname(shutil.which('xtb'))
                        print(
                            BC.OKGREEN,
                            "Found xtb in path. Setting xtbdir to:",
                            self.xtbdir,
                            BC.END
                        )
                    except:
                        print("Found no xtb executable in path. Exiting... ")
                        ashexit()
            else:
                self.xtbdir = xtbdir

            # Setting XTBHOME, required for GFN0
            os.environ['XTBHOME'] = f"{self.xtbdir}/../share/xtb"

            # Solvent line to be passed to run-call
            if solvent != None:
                self.solvent=solvent
            else:
                self.solvent=None

        else:
            print("unknown runmode. exiting")
            ashexit()


    # Set numcores method
    def set_numcores(self,numcores):
        self.numcores = numcores
    # Cleanup after run.
    def cleanup(self):
        if self.printlevel >= 2:
            print("Cleaning up old xTB files")
        files=[self.filename + '.xyz',self.filename + '.out','xtbopt.xyz','xtbopt.log','xtbrestart','molden.input','charges','pcgrad','wbo','xtbinput','pcharge','xtbtopo.mol']

        for file in files:
            try:
                os.remove(file)
            except:
                pass
    # Cleanup temp files only 
    def cleanup_temp(self):
        if self.printlevel >= 2:
            print("Cleaning up old xTB temp files")
        files=['xtbrestart','molden.input','wbo','xtbinput','pcharge','pcgrad','xtbtopo.mol']

        for file in files:
            try:
                os.remove(file)
            except:
                pass

    # Do an xTB-Numfreq Hessian instead of ASH optimization. Useful for gas-phase chemistry (avoids too much ASH printout
    def Hessian(self, fragment=None, Hessian=None, numcores=None, label=None, charge=None, mult=None):
        module_init_time=time.time()
        print(BC.OKBLUE,BC.BOLD, "------------RUNNING INTERNAL xTB Hessian-------------", BC.END)

        if fragment == None:
            print("No fragment provided to xTB Hessian. Exiting")
            ashexit()
        else:
            print("Fragment provided to Hessian")
        #
        current_coords = fragment.coords
        elems = fragment.elems

        #TODO remove
        ash.modules.module_coords.write_xyzfile(elems, current_coords, self.filename, printlevel=self.printlevel)

        # Check charge/mult
        charge,mult = check_charge_mult(charge, mult, self.theorytype, fragment, "xTBTheory.Hessian", theory=self)

        if numcores==None:
            numcores=self.numcores


        if self.printlevel >= 2:
            print("Creating inputfile:", self.filename+'.xyz')

        # Check if mult is sensible
        check_multiplicity(elems,charge,mult)

        if self.runmode=='inputfile':
            if self.periodic is True:
                # Write turbomole style coord file but in Angstrom and with PBC info
                coordfile="xtb_coord"
                ash.interfaces.interface_Turbomole.create_coord_file(elems,current_coords, write_unit='ANGS', 
                                                                     periodic_info=self.periodic_cell_dimensions, filename=coordfile)      
            else:
                # Write xyz_file if molecule
                ash.modules.module_coords.write_xyzfile(elems, current_coords, self.filename, printlevel=self.printlevel)
                coordfile=self.filename + '.xyz'

            # Run inputfile.
            if self.printlevel >= 2:
                print("------------Running xTB-------------")
                print(f"Running xtB using {numcores} cores")
                print("...")

            run_xtb_SP(self.xtbdir, self.xtbmethod, coordfile, charge, mult,
                                    Hessian=True, maxiter=self.maxiter, electronic_temp=self.electronic_temp, solvent=self.solvent,
                                    accuracy=self.accuracy, printlevel=self.printlevel, numcores=numcores, use_tblite=self.use_tblite,
                                    extraflag=self.extraflag)

            #Cleanup temp files to avoid interference with future calculations, e.g. old pcharge file can mess up xtb calcs with and without pc-embedding
            self.cleanup_temp()

            if self.printlevel >= 2:
                print("------------xTB calculation done-----")

            print("xtb Hessian calculation done")
            hessian = xtbhessiangrab(len(elems))
            print_time_rel(module_init_time, modulename='xtB Hessian-run', moduleindex=2)

            #Also setting Hessian of fragment
            fragment.hessian=hessian
            return hessian

        else:
            print("Only runmode='inputfile allowed for xTBTheory.Opt(). Exiting")
            ashexit()

    #Do an xTB-optimization instead of ASH optimization. Useful for gas-phase chemistry (avoids too much ASH printout
    def Opt(self, fragment=None, Grad=None, Hessian=None, numcores=None, label=None, charge=None, mult=None):
        module_init_time=time.time()
        print(BC.OKBLUE,BC.BOLD, "------------RUNNING INTERNAL xTB OPTIMIZATION-------------", BC.END)

        if fragment == None:
            print("No fragment provided to xTB Opt. Exiting")
            ashexit()
        else:
            print("Fragment provided to Opt")
        #
        current_coords=fragment.coords
        elems=fragment.elems

        #Check charge/mult
        charge,mult = check_charge_mult(charge, mult, self.theorytype, fragment, "xTBTheory.Opt", theory=self)

        if numcores==None:
            numcores=self.numcores


        if self.printlevel >= 2:
            print("Creating inputfile:", self.filename+'.xyz')

        #Check if mult is sensible
        check_multiplicity(elems,charge,mult)
        if self.runmode=='inputfile':
            if self.periodic is True:
                # Write turbomole style coord file but in Angstrom and with PBC info
                coordfile="xtb_coord"
                ash.interfaces.interface_Turbomole.create_coord_file(elems,current_coords, write_unit='ANGSTROM', 
                                                                     periodic_info=self.periodic_cell_dimensions, filename=coordfile)

            else:
                # Write xyz_file if molecule
                ash.modules.module_coords.write_xyzfile(elems, current_coords, self.filename, printlevel=self.printlevel)
                coordfile=self.filename + '.xyz'

            #Run inputfile.
            if self.printlevel >= 2:
                print("------------Running xTB-------------")
                print(f"Running xtB using {numcores} cores")
                print("...")

            run_xtb_SP(self.xtbdir, self.xtbmethod, coordfile, charge, mult,
                                    Opt=True, maxiter=self.maxiter, electronic_temp=self.electronic_temp, solvent=self.solvent,
                                    accuracy=self.accuracy, printlevel=self.printlevel, numcores=numcores,
                                    use_tblite=self.use_tblite, extraflag=self.extraflag)

            # Cleanup temp files to avoid interference with future calculations, e.g. old pcharge file can mess up xtb calcs with and without pc-embedding
            self.cleanup_temp()

            if self.printlevel >= 2:
                print("------------xTB calculation done-----")

            print("Grabbing optimized coordinates")
            #Grab optimized coordinates from filename.xyz
            opt_elems,opt_coords = ash.modules.module_coords.read_xyzfile("xtbopt.xyz")
            fragment.replace_coords(fragment.elems,opt_coords)

            #return
            #TODO: Check if xtB properly converged or not
            #Regardless take coordinates and go on. Possibly abort if xtb completely
        else:
            print("Only runmode='inputfile allowed for xTBTheory.Opt(). Exiting")
            ashexit()
            #Update coordinates in someway
        print("ASH fragment updated:", fragment)
        fragment.print_coords()
        # Writing out fragment file and XYZ file
        fragment.print_system(filename='Fragment-optimized.ygg')
        fragment.write_xyzfile(xyzfilename='Fragment-optimized.xyz')

        # Printing internal coordinate table
        ash.modules.module_coords.print_internal_coordinate_table_new(fragment)
        print_time_rel(module_init_time, modulename='xtB Opt-run', moduleindex=2)
        return

    #Method to grab dipole moment from an xtb outputfile (assumes run has been executed)
    def get_dipole_moment(self):
        return grab_dipole_moment(self.filename+'.out')

    # Update cell using either periodic_cell_vectors or periodic_cell_dimensions
    def update_cell(self,periodic_cell_vectors=None, periodic_cell_dimensions=None):
        print("Updating cell vectors")
        if periodic_cell_vectors is not None:
            self.periodic_cell_vectors = periodic_cell_vectors

            self.periodic_cell_dimensions = cell_vectors_to_params(periodic_cell_vectors)
        elif periodic_cell_dimensions is not None:
            self.periodic_cell_dimensions=periodic_cell_dimensions

            self.periodic_cell_vectors = cell_params_to_vectors(periodic_cell_dimensions)

    def get_cell_gradient(self):
        return self.cell_gradient

    def run(self, current_coords=None, current_MM_coords=None, MMcharges=None, qm_elems=None, mm_elems=None, printlevel=None,
                elems=None, Grad=False, PC=False, numcores=None, label=None, charge=None, mult=None):
        module_init_time=time.time()
        
        if self.runmode == 'library':
            import xtb
            from xtb.interface import Calculator, Param
            if not self._version_printed:
                version_string = print_module_version(xtb, "xTB", distribution_names=["xtb", "xtb-python"])
                self._version_printed = version_string is not None

        if MMcharges is None:
            MMcharges=[]

        if numcores is None:
            numcores=self.numcores

        if self.printlevel >= 2:
            print("------------STARTING XTB INTERFACE-------------")
            print("Object-label:", self.label)
            print("Run-label:", label)
        # Coords provided to run
        if current_coords is not None:
            pass
        else:
            print("no current_coords")
            ashexit()

        # Checking if charge and mult has been provided
        if charge is None or mult is None:
            print(BC.FAIL, "Error. charge and mult has not been defined for xTBTheory.run method", BC.END)
            ashexit()

        # What elemlist to use. If qm_elems provided then QM/MM job, otherwise use elems list
        if qm_elems is None:
            if elems is None:
                print("No elems provided")
                ashexit()
            else:
                qm_elems = elems

        # Since xTB will stupidly run even when number of unp. electrons and num-electrons don't match
        check_multiplicity(qm_elems,charge,mult)
        if self.runmode=='inputfile':
            if self.printlevel >=2:
                print("Using inputfile-based xTB interface")
            #TODO: Add restart function so that xtbrestart is not always deleted
            #Create XYZfile with generic name for xTB to run
            #inputfilename="xtb-inpfile"

            num_qmatoms=len(current_coords)
            num_mmatoms=len(MMcharges)

            if self.runmode=='inputfile':
                if self.periodic is True:
                    if self.printlevel >= 2:
                        print("Creating Turbomole-style coord file with PBC info:")
                    # Write turbomole style coord file but in Angstrom and with PBC info
                    coordfile="xtb_coord"
                    ash.interfaces.interface_Turbomole.create_coord_file(qm_elems,current_coords, write_unit='ANGSTROM', 
                                                                         periodic_info=self.periodic_cell_dimensions, filename=coordfile)

                else:
                    if self.printlevel >= 2:
                        print("Creating inputfile:", self.filename+'.xyz')
                    coordfile=self.filename + '.xyz'
                    # Write xyz_file if molecule
                    ash.modules.module_coords.write_xyzfile(qm_elems, current_coords, self.filename, printlevel=self.printlevel)

            # Run inputfile.
            if self.printlevel >= 2:
                print("------------Running xTB-------------")
                print(f"Running xtB using {numcores} cores")
                print("...")
            # Create pcharge file if PC
            if PC:
                if self.hardness == 'elements':
                    hardness = mm_elems
                else:
                    hardness = [self.hardness] * len(MMcharges)
                create_xtb_pcfile_general(current_MM_coords, MMcharges, hardness=hardness)

            # Run xTB (note: passing PC and Grad Booleans)
            run_xtb_SP(self.xtbdir, self.xtbmethod, coordfile, charge, mult, printlevel=self.printlevel, PC=PC, solvent=self.solvent,
                                    Grad=Grad, maxiter=self.maxiter, electronic_temp=self.electronic_temp, accuracy=self.accuracy, numcores=numcores,
                                    use_tblite=self.use_tblite, extraflag=self.extraflag)

            xtb_version = None
            if not self._version_printed:
                xtb_version = grab_version_from_output(self.filename + '.out', r"\*\s*xtb version\s+([^\s(]+)")
            if xtb_version is not None:
                print(f"xTB version: {xtb_version}")
                self._version_printed = True

            if self.printlevel >= 2:
                print("------------xTB calculation done-----")

            if self.grab_charges:
                # Reading default xTB charges from file charges
                self.charges = grabatomcharges_xTB()
            if self.grab_BOs:
                # Reading default xTB charges from file charges
                self.BOs = grab_bondorder_matrix(len(qm_elems))


            # Check if finished. Grab energy, gradient, pcgradient, cellgradient
            if Grad is True:
                self.energy,self.grad=xtbgradientgrab(num_qmatoms)

                # Fix for possible problem getting energy from gradient file (can happen for big systems)
                if self.energy is None:
                    # Grabbing energy from main outputfile instead
                    self.energy=xtbfinalenergygrab(self.filename+'.out')

                if self.periodic:
                    self.cell_gradient = grab_latticegrad()
                    print("cell_gradient:", self.cell_gradient)
                if PC is True:
                    # Grab pointcharge gradient. i.e. gradient on MM atoms from QM-MM elstat interaction.
                    self.pcgrad = xtbpcgradientgrab(num_mmatoms)
                    if self.printlevel >= 2:
                        print("xtb energy :", self.energy)
                        print("------------ENDING XTB-INTERFACE-------------")
                    # Cleanup temp files to avoid interference with future calculations, e.g. old pcharge file can mess up xtb calcs with and without pc-embedding
                    self.cleanup_temp()
                    print_time_rel(module_init_time, modulename='xTB run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
                    return self.energy, self.grad, self.pcgrad
                else:
                    if self.printlevel >= 2:
                        print("xtb energy :", self.energy)
                        print("------------ENDING XTB-INTERFACE-------------")
                    # Cleanup temp files to avoid interference with future calculations, e.g. old pcharge file can mess up xtb calcs with and without pc-embedding
                    self.cleanup_temp()
                    print_time_rel(module_init_time, modulename='xTB run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
                    return self.energy, self.grad
            else:
                outfile=self.filename+'.out'
                self.energy=xtbfinalenergygrab(outfile)
                if self.printlevel >= 2:
                    print("xtb energy :", self.energy)
                    print("------------ENDING XTB-INTERFACE-------------")
                # Cleanup temp files to avoid interference with future calculations, e.g. old pcharge file can mess up xtb calcs with and without pc-embedding
                self.cleanup_temp()
                print_time_rel(module_init_time, modulename='xTB run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
                return self.energy

        elif self.runmode =='library':
            if self.printlevel >= 1:
                print("------------Running xTB (library)-------------")
            #Converting Angstroms to Bohr
            coords_au=np.array(current_coords)*ash.constants.ang2bohr
            #Converting element-symbols to nuclear charges
            qm_elems_numbers=np.array(elemstonuccharges(qm_elems))
            assert len(coords_au) == len(qm_elems_numbers)
            #Choosing method
            if 'GFN2' in self.xtbmethod.upper():
                if self.printlevel >= 2:
                    print("Using GFN2 parameterization")
                param_method=Param.GFN2xTB
            elif 'GFN1' in self.xtbmethod.upper():
                if self.printlevel >= 2:
                    print("Using GFN1 parameterization")
                param_method=Param.GFN1xTB
            elif 'GFN0' in self.xtbmethod.upper():
                if self.printlevel >= 2:
                    print("Using GFN0 parameterization")
                param_method=Param.GFN0xTB
            elif 'GFNFF' in self.xtbmethod.upper():
                if self.printlevel >= 2:
                    print("Using GFNFF parameterization")
                    print("warning: experimental")
                param_method=Param.GFNFF
            elif 'IPEA' in self.xtbmethod.upper() :
                if self.printlevel >= 2:
                    print("Using IPEA parameterization")
                param_method=Param.IPEAxTB
            else:
                print("unknown xtbmethod")
                ashexit()

            #Creating calculator using Hamiltonian and coordinates
            #Setting charge and mult

            #first run call: create new object containing coordinates and settings
            if self.calcobject == None:
                print("Creating new xTB calc object")
                # Storing number of elements
                self.stored_atoms_sum=sum(qm_elems_numbers)
                self.calcobject = Calculator(param_method, qm_elems_numbers, coords_au, charge=charge, uhf=mult-1)
                self.calcobject.set_verbosity(self.verbosity)
                self.calcobject.set_electronic_temperature(self.electronic_temp)
                self.calcobject.set_max_iterations(self.maxiter)
                self.calcobject.set_accuracy(self.accuracy)
                # Solvent
                if self.solvent_object != None:
                    print("Setting solvent to:", self.solvent_object)
                    self.calcobject.set_solvent(self.solvent_object)
            # next run calls: only update coordinates
            else:
                if self.printlevel >= 2:
                    print("Updating coordinates in xTB calcobject")
                if sum(qm_elems_numbers) != self.stored_atoms_sum:
                    print("Warning: Coordinates not consistent with previous elements.")
                    print("Creating new xTB calc object")
                    # Storing number of elements
                    self.stored_atoms_sum=sum(qm_elems_numbers)
                    self.calcobject = Calculator(param_method, qm_elems_numbers, coords_au, charge=charge, uhf=mult-1)
                    self.calcobject.set_verbosity(self.verbosity)
                    self.calcobject.set_electronic_temperature(self.electronic_temp)
                    self.calcobject.set_max_iterations(self.maxiter)
                    self.calcobject.set_accuracy(self.accuracy)
                    # Solvent
                    if self.solvent_object != None:
                        print("Setting solvent to:", self.solvent_object)
                        self.calcobject.set_solvent(self.solvent_object)
                else:
                    self.calcobject.update(coords_au)

            #QM/MM pointcharge field
            #calc.
            if PC is True:
                if self.printlevel >= 2:
                    print("Using PointCharges")
                mmcharges=np.array(MMcharges)
                #print("Setting external point charges")
                #print("num MM charges", len(MMcharges))
                #print(MMcharges)
                #print("num MM coords", len(current_MM_coords))
                #print(current_MM_coords)
                MMcoords_au=np.array(current_MM_coords)*ash.constants.ang2bohr
                #print(MMcoords_au)
                #NOTE: Are these element nuclear charges or what ?
                numbers=np.array([9999 for i in MMcharges])
                #print("numbers:", numbers)
                self.calcobject.set_external_charges(numbers,mmcharges,MMcoords_au)

            #Run
            #TODO: Can we turn off gradient calculation somewhere?
            if self.printlevel >= 2:
                print("Running xtB using {} cores".format(self.numcores))
            res = self.calcobject.singlepoint()
            if PC is True:
                #Releasing charges right away, otherwise they stay on the cached calcobject and mess up the next xtb calc with or without pc-embedding
                self.calcobject.release_external_charges()
            if self.printlevel >= 2:
                print("------------xTB calculation done-------------")
            if Grad == True:
                if self.printlevel >= 2:
                    print("Grad is True")
                self.energy = res.get_energy()
                self.grad =res.get_gradient()
                if self.printlevel >= 2:
                    print("xtb energy :", self.energy)
                if PC == True:
                    #Grab pointcharge gradient from the Results object (xtb-python names it get_pc_gradient).
                    pcgrad_method = getattr(res, 'get_pc_gradient', getattr(res, 'get_PCgradient', None))
                    if pcgrad_method is None:
                        print(BC.WARNING,"This xtb-python version does not wrap the xtb_getPCGradient C-function, so the pointcharge gradient can not be grabbed.",BC.END)
                        print("If you were trying to use xtb in a QM/MM object then you have to switch to runmode='inputfile' instead")
                        ashexit()
                    self.pcgrad = pcgrad_method(len(MMcharges))
                    if self.printlevel >= 2:
                        print("------------ENDING XTB-INTERFACE-------------")
                        print_time_rel(module_init_time, modulename='xTBlib run', moduleindex=2)
                    return self.energy, self.grad, self.pcgrad
                else:
                    if self.printlevel >= 2:
                        print("------------ENDING XTB-INTERFACE-------------")
                    if self.printlevel >= 2:
                        print_time_rel(module_init_time, modulename='xTBlib run', moduleindex=2)
                    return self.energy, self.grad

            else:
                #NOTE: Gradient has still been calculated but is ignored. Not sure how to turn off
                self.energy = res.get_energy()
                if self.printlevel >= 2:
                    print("xtb energy :", self.energy)
                print("------------ENDING XTB-INTERFACE-------------")
                print_time_rel(module_init_time, modulename='xTBlib run', moduleindex=2)
                return self.energy

# Grab Final single point energy
def xtbfinalenergygrab(file):
    Energy=None
    with open(file, encoding='utf-8') as f:
        for line in f:
            if 'TOTAL ENERGY' in line:
                Energy=float(line.split()[-3])
    return Energy


#Grab Hessian from xtb Hessian file
def xtbhessiangrab(numatoms):
    hessdim=numatoms*3
    hessarray2d=np.zeros((hessdim, hessdim))
    i=0; j=0
    with open('hessian') as f:
        for line in f:
            if '$hessian' not in line:
                l = line.split()
                if j == hessdim:
                    i+=1;j=0
                for val in l:
                    hessarray2d[i,j] = val
                    j+=1
    return hessarray2d
#Grab gradient and energy from gradient file
def xtbgradientgrab(numatoms):
    grab=False
    gradient = np.zeros((numatoms, 3))
    count=0
    #Converting Fortran D exponent to E
    t = 'string'.maketrans('D', 'E')
    #Reading file backwards so adding to gradient backwards too
    row=numatoms-1
    #Read file in reverse
    with open('gradient') as f:
        for line in reverse_lines(f):
            if '  cycle =' in line:
                # Checking if energy is a number or asterisk (can happen for big systems)
                en_entry = line.split("SCF energy =")[1].split()[0]
                if '*' in en_entry:
                    energy = None
                else: 
                    energy = float(line.split("SCF energy =")[1].split()[0])
                return energy, gradient
            if count==numatoms:
                grab=False
            if grab==True:
                gradient[row] = [float( line.split()[0].translate(t)), float(line.split()[1].translate(t)),
                                 float(line.split()[2].translate(t))]
                count+=1
                row-=1
            if '$end' in line:
                grab=True


def xtbVIPgrab(file):
    with open(file) as f:
        for line in f:
            if 'delta SCC IP (eV):' in line:
                VIP=float(line.split()[-1])
    return VIP

def xtbVEAgrab(file):
    with open(file) as f:
        for line in f:
            if 'delta SCC EA' in line:
                VEA=float(line.split()[-1])
    return VEA

# Run xTB single-point job
def run_xtb_SP(xtbdir, xtbmethod, coordfile, charge, mult, Grad=False, Opt=False, Hessian=False, maxiter=500, PC=False,
    electronic_temp=300, accuracy=0.1, solvent=None, printlevel=2, numcores=1, use_tblite=False, extraflag=None):

    if solvent is None:
        solvent_line1=""
        solvent_line2=""
    else:
        solvent_line1="--alpb"
        solvent_line2=solvent

    # Spinpolarization or not
    if 'SP' in xtbmethod.upper():
        if printlevel > 1:
            print("Spin polarization requested")
        use_tblite=True
        spinpol_flag="--spinpol"
    else:
        if printlevel > 1:
            print("No spin polarization")
        spinpol_flag=""

    # Use tblite or not
    if use_tblite is True:
        tblite_flag="--tblite"
    else:
        tblite_flag=""


    # Optional extraflag
    if extraflag is None:
        extraflag=""

    basename = coordfile.split('.')[0]
    uhf=mult-1

    if PC is True:
        # Writing xtbinputfile to disk so that we use ORCA-style PCfile and embedding
        with open('xtbinput', 'w') as xfile:
            xfile.write('$embedding\n')
            xfile.write('interface=orca\n')
            xfile.write('end\n')
        xtbembed_line1="--input"
        xtbembed_line2="xtbinput"
    else:
        xtbembed_line1=""
        xtbembed_line2=""

    gxtb=False
    if 'GFN2' in xtbmethod.upper():
        xtbflag = 2
    elif 'GFN1' in xtbmethod.upper():
        xtbflag = 1
    elif 'GFN0' in xtbmethod.upper():
        xtbflag = 0
    elif 'GFNFF' in xtbmethod.upper():
        print("GFN-FF has been chosen")
    elif 'GXTB' in xtbmethod.upper() or 'G-XTB' in xtbmethod.upper() :
        print("g-xtb has been chosen")
        gxtb = True
    else:
        print(f"Unknown xtbmethod chosen ({xtbmethod}). Exiting...")
        ashexit()

    #Going through what flag to pass to xtb
    if Grad:
        jobflag="--grad"
    elif Opt:
        jobflag="--opt"
    elif Hessian:
        #Remove old hessian file
        try:
            os.remove("hessian")
        except:
            pass
        jobflag="--hess"
    else:
        jobflag="" #NOTE.

    if 'GFNFF' in xtbmethod.upper():
        command_list=[xtbdir + '/xtb', coordfile, '--gfnff', jobflag, '--chrg', str(charge), '--uhf', str(uhf), '--iterations', str(maxiter), tblite_flag, spinpol_flag,
                    '--etemp', str(electronic_temp), '--acc', str(accuracy), '--parallel', str(numcores), solvent_line1, solvent_line2, xtbembed_line1, xtbembed_line2, extraflag]
    elif gxtb:

        command_list=[xtbdir + '/xtb', coordfile, '--gxtb', jobflag, '--chrg', str(charge), '--uhf', str(uhf), '--iterations', str(maxiter), tblite_flag, spinpol_flag,
                    '--etemp', str(electronic_temp), '--acc', str(accuracy), '--parallel', str(numcores), solvent_line1, solvent_line2, xtbembed_line1, xtbembed_line2, extraflag]
    else:
        command_list=[xtbdir + '/xtb', coordfile, '--gfn', str(xtbflag), jobflag, '--chrg', str(charge), '--uhf', str(uhf), '--iterations', str(maxiter), tblite_flag, spinpol_flag,
                    '--etemp', str(electronic_temp), '--acc', str(accuracy), '--parallel', str(numcores), solvent_line1, solvent_line2, xtbembed_line1, xtbembed_line2, extraflag]

    # Remove empty arguments
    command_list=list(filter(None, command_list))


    if printlevel >= 1:
        print("Running xtb with these arguments:", command_list)

    # Catching errors best we can
    try:
        with open(basename+'.out', 'w') as ofile:
            process = sp.run(command_list, check=True, stdout=ofile, stderr=ofile, universal_newlines=True)
            if process.returncode == 0:
                print_if_level("xTB job succeeded.",printlevel,2)
                return
    except sp.CalledProcessError:
        print("xTB subprocess gave error.")
        if Hessian == True:
            if os.path.exists("hessian"):
                print("Hessian file was still created, ignoring error and continuing.")
                return
            else:
                print("Hessian file was not created. Check xtb output for error")
                ashexit()
        else:
            #Some other error. Restarting without xtbrestart (in case a bad one) and trying again.
            print("Something went wrong with xTB. ")
            #TODO: Check for SCF convergence?
            print("Removing xtbrestart MO-file and trying to run again")
            try:
                os.remove("xtbrestart")
            except FileNotFoundError:
                print("No xtbrestart file present")
            shutil.copyfile(basename+'.out', basename+'_firstrun.out')
            try:
                with open(basename+'.out', 'w') as ofile:
                    process = sp.run(command_list, check=True, stdout=ofile, stderr=ofile, universal_newlines=True)
                if process.returncode == 0:
                    return
            except:
                print("Still an xtb problem. Exiting. Check xtb outputfile")
                ashexit()
    else:
        print("some other error")
        print("process:", process)
        print("process returncode", process.returncode)
        ashexit()



# Run GFN-xTB single-point job (for multiprocessing execution) for both state A and B (e.g. VIE calc)
#Takes 1 argument: line with xyzfilename and the xtb options.
#Runs inside separate dir
def run_gfnxtb_SPVIE_multiproc(line):
    basename=line.split()[0].split('.')[0]
    xyzfile=line.split()[0]
    #Create dir for snapshot
    os.mkdir(basename)
    os.chdir(basename)
    #Copy xyzfile into it
    shutil.copyfile('../'+xyzfile, './'+xyzfile)
    #Copy pointcharge file into dir as pcharge
    shutil.copyfile('../'+basename+'.pc', './pcharge')
    os.listdir()
    #Silly way of getting arguments from line-string again.
    gfnoption=line.split()[1]
    chargeA=line.split()[2]
    uhfA=line.split()[3]
    chargeB=line.split()[4]
    uhfB=line.split()[5]
    with open(basename+'_StateA.out', 'w') as ofile:
        process = sp.run([ash.settings_solvation.xtbdir + '/xtb', xyzfile, '--gfn', gfnoption, '--chrg', chargeA, '--uhf', uhfA ], check=True, stdout=ofile, stderr=ofile, universal_newlines=True)
    with open(basename+'_StateB.out', 'w') as ofile:
        process = sp.run([ash.settings_solvation.xtbdir + '/xtb', xyzfile, '--gfn', gfnoption, '--chrg', chargeB, '--uhf', uhfB ], check=True, stdout=ofile, stderr=ofile, universal_newlines=True)
    os.chdir('..')

# Run xTB VIP single-point job (for multiprocessing execution)
#Takes 1 argument: line with xyzfilename and the xtb options
#PROBLEM: IPEA option has convergence issues for occasional snapshots.
#DISCOURAGED
def run_xtb_VIP_multiproc(line):
    basename=line.split()[0].split('.')[0]
    xyzfile=line.split()[0]
    #Create dir for snapshot
    os.mkdir(basename)
    os.chdir(basename)
    shutil.copyfile('../'+xyzfile, './'+xyzfile)
    chargeseg1=line.split()[1]
    chargeseg2=line.split()[2]
    uhfseg1=line.split()[3]
    uhfseg2=line.split()[4]
    ipseg=line.split()[5]
    with open(basename+'.out', 'w') as ofile:
        process = sp.run([ash.settings_solvation.xtbdir + '/xtb', xyzfile, chargeseg1, chargeseg2, uhfseg1, uhfseg2, ipseg], check=True, stdout=ofile, stderr=ofile, universal_newlines=True)
    os.chdir('..')

#Using IPEA-xtB method for IP calculations
def run_xtb_VIP(xyzfile, charge, mult):
    basename = xyzfile.split('.')[0]
    uhf=mult-1
    with open(basename+'.out', 'w') as ofile:
        process = sp.run([ash.settings_solvation.xtbdir + '/xtb', basename+'.xyz', '--vip', '--chrg', str(charge), '--uhf', str(uhf) ], check=True, stdout=ofile, universal_newlines=True)


#def run_inputfile_xtb(xyzfile, xtbmethod, chargeA, multA, chargeB, multB):
#    blankline()
#    print("Launching xTB job in serial")
#    print("Number of CPU cores: ", mp.cpu_count())
#    print("XYZ file:", xyzfiles)
#    run_xTB_SP
#    print("Calculations is done")

#TODO: Deal with pcharge pointcharge file.
def run_inputfiles_in_parallel_xtb(xyzfiles, xtbmethod, chargeA, multA, chargeB, multB):
    import multiprocessing as mp
    blankline()
    NumCoresToUse=ash.settings_solvation.NumCores
    print("Launching xTB jobs in parallel")
    print("OMP_NUM_THREADS:", os.environ['OMP_NUM_THREADS'])
    xTBCoresRestriction = False
    if xTBCoresRestriction==True:
        NumCoresToUse=8
        print("xTBCoresRestriction Active!")
        print("Restricting multiprocessing cores to:", NumCoresToUse)
    print("Number of CPU cores: ", NumCoresToUse)
    blankline()
    print("Number of XYZ files:", len(xyzfiles))
    print("Running snapshots in parallel")
    #Create lines to serve as arguments to run_xtb_SP_multiproc
    inputlines=[]
    uhfA=multA-1
    uhfB=multB-1
    pool = mp.Pool(NumCoresToUse)
    if 'GFN' in xtbmethod.upper():
        print("GFN xTB flag")
        print("Will do 2 calculations for State A and State B")
        print("StateA: Charge: {} Mult: {}".format(chargeA, multA))
        print("StateB: Charge: {} Mult: {}".format(chargeB, multB))
        if 'GFN2' in xtbmethod.upper():
            xtbflag=2
        elif 'GFN1' in xtbmethod.upper():
            xtbflag=1
        elif 'GFN0' in xtbmethod.upper():
            xtbflag=0
        for xyzfile in xyzfiles:
            #Passing line with all info to run_gfnxtb_SPVIE_multiproc. Charge/Mult separated in function
            line="{} {} {} {} {} {}".format(xyzfile, xtbflag, chargeA, uhfA, chargeB, uhfB)
            inputlines.append(line)
        results = pool.map(run_gfnxtb_SPVIE_multiproc, [l for l in inputlines])
    elif 'VIP' or 'VEA' or 'VIPEA' in xtbmethod.upper():
        print("IP/EA option. Will do VIP/VEA calculation")
        if 'VIP' in xtbmethod.upper():
            print("VIP xtB flag!")
            xtbflag='--vip'
        elif 'VEA' in xtbmethod.upper():
            print("VEA xtB flag!")
            xtbflag = '--vea'
        elif 'VIPEA' in xtbmethod.upper():
            print("VIPEA xtB flag!")
            xtbflag = '--vipea'
        for xyzfile in xyzfiles:
            line = "{} --chrg {} --uhf {} {}".format(xyzfile, chargeA, uhfA, xtbflag )
            inputlines.append(line)

        results = pool.map(run_xtb_VIP_multiproc, [l for l in inputlines])

    pool.close()
    print("xTB Calculations are done")


#Create xTB pointcharge file based on provided list of elems and coords (MM region elems and coords) and charges for solvent unit.
#Assuming elems and coords list are in regular order, e.g. for TIP3P waters: O H H O H H etc.
#Using Bohrs for xTB. Will be renamed to pcharge when copied to dir.
#Hardness parameter removes the damping used by xTB.
def create_xtb_pcfile_solvent(name,elems,coords,solventunitcharges,bulkcorr=False):
    #Creating list of pointcharges based on solventunitcharges and number of elements provided
    #Modifying
    pchargelist=solventunitcharges*int(len(elems)/len(solventunitcharges))
    bohr2ang=ash.constants.bohr2ang
    hardness=200
    #https://xtb-docs.readthedocs.io/en/latest/pcem.html
    with open(name+'.pc', 'w') as pcfile:
        pcfile.write(str(len(elems))+'\n')
        for p,c in zip(pchargelist,coords):
            line = "{} {} {} {} {}".format(p, c[0]/bohr2ang, c[1]/bohr2ang, c[2]/bohr2ang, hardness)
            pcfile.write(line+'\n')

# General xtb pointchargefile creation
# Using ORCA-style format: pc-coords in Å
def create_xtb_pcfile_general(coords,pchargelist,hardness=1000):
    bohr2ang=ash.constants.bohr2ang
    #https://xtb-docs.readthedocs.io/en/latest/pcem.html
    with open('pcharge', 'w') as pcfile:
        pcfile.write(str(len(pchargelist))+'\n')
        for p,c,h in zip(pchargelist,coords,hardness):
            line = "{} {} {} {} {}".format(p, c[0], c[1], c[2], h)
            pcfile.write(line+'\n')


# Grab pointcharge gradient (Eh/Bohr) from xtb pcgrad file
def xtbpcgradientgrab(numatoms, file="pcgrad"):
    with open(file) as pgradfile:
        text = pgradfile.read()
    # Fast path: a file of exactly numatoms x 3 numbers is converted in one go
    values = text.split()
    if len(values) == 3*numatoms:
        return np.array(values, dtype=float).reshape(numatoms, 3)
    # Otherwise (extra columns or fewer lines) read the first 3 columns line by line
    lines = text.splitlines()
    # A file holding more rows than point charges is not a format variation: it is a
    # leftover pcgrad from an earlier calculation with a different number of point
    # charges. Reading it would give a gradient silently belonging to another system.
    if len(lines) > numatoms:
        raise ValueError(
            f"{file} contains {len(lines)} rows but {numatoms} point charges were used. "
            f"This usually means a stale {file} from a previous calculation was left in "
            f"the work directory. Remove it and rerun.")
    gradient = np.zeros((numatoms, 3))
    for count,line in enumerate(lines):
        val_x, val_y, val_z = line.split()[:3]
        gradient[count] = [float(val_x), float(val_y), float(val_z)]
    return gradient

# Grab xTB charges. Assuming default xTB charges that are inside file charges
def grabatomcharges_xTB(filepath="charges"):
    charges=[]
    with open(filepath) as file:
        for line in file:
            charges.append(float(line.split()[0]))
    return charges

def grab_latticegrad(file="gradlatt"):
    gradient = np.zeros((3, 3))
    counter=0
    with open(file) as f:
        for i,line in enumerate(f):
            if '$end' in line:
                break
            if i >= 5:
                gradient[counter,0] = line.split()[0]
                gradient[counter,1] = line.split()[1]
                gradient[counter,2] = line.split()[2]
                counter+=1
    return gradient
            


#Grab xTB charges from outputfile. Choice between Mulliken and CM5
def grabatomcharges_xTB_output(filename, chargemodel="CM5"):
    if chargemodel== "Mulliken":
        col=1
    elif chargemodel == "CM5":
        col=2
    charges=[]
    Grab=False
    with open(filename) as file:
        for line in file:
            if Grab:
                if len(line.split()) == 6:
                    charges.append(float(line.split()[col]))
            if 'Mulliken/CM5 charges' in line:
                Grab=True
            if 'Wiberg/Mayer' in line:
                Grab=False

    return charges

def grab_dipole_moment(outfile):
    grab=False
    dipole_moment = []
    with open(outfile) as f:
        for line in f:
            if grab is True:
                if 'Debye' in line:
                    dipole_moment.append(float(line.split()[0]))
                    dipole_moment.append(float(line.split()[1]))
                    dipole_moment.append(float(line.split()[2]))
                    print("dipole_moment:", dipole_moment)
            if ' dipole moment from electron density' in line:
                grab=True
    return dipole_moment

def grab_bondorder_matrix(numatoms):
    BO = np.zeros((numatoms, numatoms))
    with open("wbo") as f:
        lines=f.readlines()
    for l in lines:
        i,j,b=l.split()
        BO[int(i)-1,int(j)-1] = float(b)
        BO[int(j)-1,int(i)-1] = float(b)
    return BO



#TODO:
# periodic
# PCs

# TODO : file-restart capability via npz

# Interface to tbliteTheory
class tbliteTheory(Theory):
    def __init__(self, method=None, printlevel=2, numcores=1, spinpol=False, solvation_method=None, solvent_name=None, solvent_eps=None,
                 maxiter=500, electronic_temp=9.5e-4, accuracy=1.0, grab_BOs=False, grab_charges=False, grab_DM=False, autostart=True,
                 periodic=False, periodic_cell_dimensions=None, periodic_cell_vectors=None):
        super().__init__()
        print_line_with_mainheader("tblite INTERFACE")
        print("method:", method)
        self.theorytype="QM"
        self.analytic_hessian=False
        self.theorynamelabel = "tblite"
        self.printlevel = printlevel
        self.method=method

        #
        self.accuracy=accuracy
        self.maxiter=maxiter
        self.electronic_temp=electronic_temp
        self.spinpol=spinpol
        # Solvation
        self.solvation_method=solvation_method
        self.solvent_name=solvent_name
        self.solvent_eps=solvent_eps

        #
        self.grab_BOs=grab_BOs
        self.grab_charges=grab_charges
        self.grab_DM=grab_DM


        # Autostart
        self.autostart=autostart
        # Results. Used to store results after run, can be used to restart
        # Initially None, will be set after run
        self.results=None

        # Parallelization
        print("Setting number of cores for tblite to: OMP_NUM_THREADS=", numcores)
        os.environ['OMP_NUM_THREADS'] = str(numcores)

        # Periodic boundary conditions
        self.periodic=periodic
        if self.periodic:
            print("Periodic boundary conditions enabled")
            self.periodic_dims=np.array([True,True,True])
            if periodic_cell_dimensions is None and periodic_cell_vectors is None:
                print("Error: If periodic is True, either periodic_cell_dimensions or periodic_cell_vectors need to be set")
                print("periodic_cell_dimensions: (a,b,c,alpha,beta,gamma) in units of Å and °")
                print("periodic_cell_vectors: 3x3 array in units of Å")
                ashexit()
            elif periodic_cell_dimensions is not None and periodic_cell_vectors is not None:
                print("Error: periodic_cell_dimensions and periodic_cell_vectors can not both be set")
                print("periodic_cell_dimensions: (a,b,c,alpha,beta,gamma) in units of Å and °")
                print("periodic_cell_vectors: 3x3 array in units of Å")
                ashexit()
            elif periodic_cell_dimensions is not None:
                print("periodic_cell_dimensions:", periodic_cell_dimensions)
                # Convert to cell vectors
                self.periodic_cell_vectors = cell_params_to_vectors(periodic_cell_dimensions)
            else:
                self.periodic_cell_vectors = periodic_cell_vectors
                self.periodic_cell_dimensions = cell_vectors_to_params(periodic_cell_vectors)
            # Note: using cell vectors
            print("Cell vectors (Å)", self.periodic_cell_vectors)
        try:
            import tblite
            print_module_version(tblite, "tblite", distribution_names=["tblite", "tblite-python"])
        except Exception as e:
            print("Problem importing tblite library. Have you installed tblite properly ?")
            print("See: https://github.com/tblite/tblite")
            print("Installation might be done like this:")
            print("  mamba install tblite")
            print("  mamba install tblite-python")
            print("Full error message:", e)
            ashexit(code=9)
    # Update cell using either periodic_cell_vectors or periodic_cell_dimensions
    def update_cell(self,periodic_cell_vectors=None, periodic_cell_dimensions=None):
        print("Updating cell vectors")
        if periodic_cell_vectors is not None:
            self.periodic_cell_vectors = periodic_cell_vectors

            self.periodic_cell_dimensions = cell_vectors_to_params(periodic_cell_vectors)
        elif periodic_cell_dimensions is not None:
            self.periodic_cell_dimensions=periodic_cell_dimensions

            self.periodic_cell_vectors = cell_params_to_vectors(periodic_cell_dimensions)

    def get_cell_gradient(self):
        return self.cell_gradient

    def run(self, current_coords=None, current_MM_coords=None, MMcharges=None, qm_elems=None, mm_elems=None,
            elems=None, Grad=False, PC=False, numcores=None, restart=False, label=None,
            charge=None, mult=None):

        module_init_time=time.time()
        import tblite.interface as tb

        # Checking if charge and mult has been provided
        if charge is None or mult is None:
            print(BC.FAIL, "Error. charge and mult has not been defined for tbliteTheory.run method", BC.END)
            ashexit()

        # What elemlist to use. If qm_elems provided then QM/MM job, otherwise use elems list
        if qm_elems is None:
            if elems is None:
                print("No elems provided")
                ashexit()
            else:
                qm_elems = elems

        #Preparing coords
        coords_au=np.array(current_coords)*ash.constants.ang2bohr
        qm_elems_numbers=np.array(elemstonuccharges(qm_elems))

        # Creating xtb calculator object
        # TODO: Update object instead of creating new every time
        if self.periodic is True:
            # Changing units from Ang to Bohr
            xtb = tb.Calculator(self.method, qm_elems_numbers, coords_au, charge=charge, uhf=mult-1,
                                lattice=self.periodic_cell_vectors * ash.constants.ang2bohr, periodic=self.periodic_dims)
        else:
            xtb = tb.Calculator(self.method, qm_elems_numbers, coords_au, charge=charge, uhf=mult-1)

        # set attributes
        xtb.set("max-iter", self.maxiter)
        xtb.set("temperature", self.electronic_temp)
        xtb.set("accuracy", self.accuracy)
        xtb.set("verbosity",self.printlevel)
        # Spinpolarization
        if self.spinpol:
            print("activating spin polarization")
            xtb.add("spin-polarization")
        # Solvation
        if self.solvation_method is not None:
            print("activating solvation method:", self.solvation_method)
            if 'alpb' in self.solvation_method.lower():
                print("ALPB solvation model with solvent:", self.solvent_name)
                xtb.add("alpb-solvation", self.solvent_name)
            elif 'gbsa' in self.solvation_method.lower():
                print("GBSA solvation model with solvent:", self.solvent_name)
                xtb.add("gbsa-solvation", self.solvent_name)
            elif 'cpcm' in self.solvation_method.lower():
                print("CPCM solvation model with eps:", self.solvent_eps)
                xtb.add("cpcm-solvation", self.solvent_eps)
            
        #Run
        if self.autostart is True and self.results is not None:
            print_if_level("Auto-starting tblite calculation using previous results object", self.printlevel,2)
            print_if_level("Warning: if this leads to problems, set autostart=False in tbliteTheory", self.printlevel,2)
            self.results = xtb.singlepoint(self.results)
        else:
            print("Starting new tblite singlepoint calculation")
            self.results = xtb.singlepoint()


        self.energy = self.results.get("energy")
        print("Tblite energy:", self.energy)
        # Periodic
        if self.periodic:
            # Grab the virial
            virial = self.results.get("virial")
            # Convert virial to cell gradient
            self.cell_gradient = np.dot(virial,np.linalg.inv(self.periodic_cell_vectors * ash.constants.ang2bohr).T)
            print("cell_gradient", self.cell_gradient)
        #Charges
        if self.grab_charges:
            self.charges = self.results.get("charges")
        #Bond orders
        if self.grab_BOs:
            self.BOs = self.results.get("bond-orders")
        #DM
        if self.grab_DM:
            self.DM = self.results.get("density-matrix")

        #Gradient
        if Grad:
            self.gradient = self.results.get("gradient")

        if Grad:
            print_time_rel(module_init_time, modulename='tblite run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            return self.energy, self.gradient
        else:
            print_time_rel(module_init_time, modulename='tblite run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            return self.energy


# STANDALONE GFNFF (https://github.com/pprcht/gfnff/tree/master)

class GFNFFTheory:
    def __init__(self, printlevel=2, label="GFNFF", numcores=1, gfnff_printlevel=0,
                 reinit_every_step=False, periodic=False, 
                 periodic_cell_dimensions=None, periodic_cell_vectors=None):
        """
        reinit_every_step : rebuild GFN-FF topology at every call (default False).
            GFN-FF derives its topology from the first geometry, so for a fixed-topology
            run (opt, MD, scans without bond breaking) keep this False. Set True if
            connectivity changes along the job.

        """
        try:
            from gfnff import GFNFFCalculator
        except ImportError:
            print("Error: gfnff not found. Install with: pip install gfnff")
            ashexit()
        self._GFNFFCalculator = GFNFFCalculator

        self.theorynamelabel = "GFNFF"
        self.theorytype = "QM"
        self.analytic_hessian = True
        self.label = label
        self.printlevel = printlevel
        self.numcores = numcores
        self.gfnff_printlevel = gfnff_printlevel
        self.reinit_every_step = reinit_every_step

        self.periodic=periodic
        self.periodic_cell_dimensions=periodic_cell_dimensions
        self.periodic_cell_vectors=periodic_cell_vectors

        if self.periodic is True:
            print("Periodic boundary conditions enabled. Will pass periodicity information to GFN-FF")
            # What information to use
            if periodic_cell_dimensions is None and periodic_cell_vectors is None:
                print("Error: If periodic is True, either periodic_cell_dimensions or periodic_cell_vectors need to be set")
                print("periodic_cell_dimensions: (a,b,c,alpha,beta,gamma) in units of Å and °")
                print("periodic_cell_vectors: 3x3 array in units of Å")
                ashexit()
            elif periodic_cell_dimensions is not None and periodic_cell_vectors is not None:
                print("Error: periodic_cell_dimensions and periodic_cell_vectors can not both be set")
                ashexit()
            elif periodic_cell_dimensions is not None:
                print("periodic_cell_dimensions:", periodic_cell_dimensions)
                # Convert to cell vectors
                self.periodic_cell_vectors = cell_params_to_vectors(periodic_cell_dimensions)
            elif periodic_cell_vectors is not None:
                self.periodic_cell_dimensions = cell_vectors_to_params(periodic_cell_vectors)

        self.calc = None
        self._numbers = None
        self._charge = None
        self.energy = None
        self.gradient = None
        self.partial_charges = None

    def set_numcores(self, numcores):
        # GFN-FF uses OpenMP; set via OMP_NUM_THREADS before the library is loaded
        self.numcores = numcores

    def cleanup(self):
        if self.calc is not None:
            try:
                self.calc.deallocate()
            except Exception:
                pass
            self.calc = None

    def _init_calc(self, numbers, pos_bohr, charge, lattice_bohr=None):
        self.cleanup()
        pbc_kwargs = {}
        if lattice_bohr is not None:
            pbc_kwargs = dict(lattice=lattice_bohr, npbc=3)
        self.calc = self._GFNFFCalculator(numbers, pos_bohr, charge=charge,
                                          printlevel=self.gfnff_printlevel)
        self._numbers = numbers.copy()
        self._charge = charge
        self._periodic = lattice_bohr is not None

    def _prep(self, current_coords, elems, charge):
        if charge is None:
            print("Error: GFNFFTheory requires a charge (pass charge= to the job)")
            ashexit()
        numbers = elemstonuccharges(elems)
        pos_bohr = np.ascontiguousarray(np.asarray(current_coords, dtype=np.float64)
                                        * ash.constants.ang2bohr)
        return numbers, pos_bohr

    @staticmethod
    def _cell_from_dimensions(dims):
        """[a,b,c,alpha,beta,gamma] (Angstrom, degrees) -> 3x3 row-vector matrix
        (a along x, b in the xy-plane, standard crystallographic convention)."""
        a, b, c, al, be, ga = [float(x) for x in dims]
        al, be, ga = np.radians([al, be, ga])
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
        return np.array([[a, 0.0, 0.0],
                         [b * np.cos(ga), b * np.sin(ga), 0.0],
                         [cx, cy, cz]])

    def _get_lattice_bohr(self, periodic, periodic_cell_vectors, periodic_cell_dimensions):
        if not periodic:
            return None
        if periodic_cell_vectors is not None:
            cell = np.asarray(periodic_cell_vectors, dtype=np.float64).reshape(3, 3)
        elif periodic_cell_dimensions is not None:
            cell = self._cell_from_dimensions(periodic_cell_dimensions)
        else:
            print("Error: periodic=True but neither periodic_cell_vectors nor "
                  "periodic_cell_dimensions was provided")
            ashexit()
        return np.ascontiguousarray(cell * ash.constants.ang2bohr)

    def run(self, current_coords=None, current_MM_coords=None, MMcharges=None, qm_elems=None,
            elems=None, Grad=False, PC=False, numcores=None, restart=False, label=None,
            charge=None, mult=None):
        module_init_time = time.time()
        if PC:
            print("Error: GFNFFTheory does not support point charges (PC=True)")
            ashexit()
        if numcores is not None:
            self.numcores = numcores
        if qm_elems is None:
            qm_elems = elems
        if mult not in (None, 1):
            print("Warning: GFN-FF is a force field with no spin state; mult is ignored")

        numbers, pos_bohr = self._prep(current_coords, qm_elems, charge)
        lattice_bohr = self._get_lattice_bohr(self.periodic, self.periodic_cell_vectors,
                                                    self.periodic_cell_dimensions)
        # (Re)build topology if needed
        needs_init = (self.calc is None or self.reinit_every_step
                      or charge != self._charge
                      or len(numbers) != len(self._numbers)
                      or not np.array_equal(numbers, self._numbers))
        if needs_init:
            self._init_calc(numbers, pos_bohr, charge)

        energy, gradient, sigma = self.calc.singlepoint(numbers, pos_bohr, lattice=lattice_bohr)
        self.energy = float(energy)
        self.gradient = np.asarray(gradient, dtype=np.float64).reshape(len(numbers), 3)
        self.stress = np.asarray(sigma, dtype=np.float64)  # Hartree, zero if non-periodic
        self.partial_charges = np.asarray(self.calc.charges())
        print("Partial_charges:", self.partial_charges)
        if self.printlevel >= 2:
            print(f"{self.theorynamelabel} energy: {self.energy:.10f} Eh")
        print_time_rel(module_init_time, modulename=f"{self.theorynamelabel} run", moduleindex=2)

        if Grad:
            return self.energy, self.gradient
        return self.energy

    def get_hessian(self, current_coords, elems, charge=0):
        """Analytic Hessian (3N x 3N, Eh/Bohr^2). Non-periodic only."""
        numbers, pos_bohr = self._prep(current_coords, elems, charge)
        if self.calc is None or charge != self._charge or not np.array_equal(numbers, self._numbers):
            self._init_calc(numbers, pos_bohr, charge)
        hessian, _energy, _gradient = self.calc.hessian(numbers, pos_bohr)
        return np.asarray(hessian)