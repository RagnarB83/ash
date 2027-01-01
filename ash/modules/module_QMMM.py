import copy
import time
import numpy as np
import math

import ash.modules.module_coords
from ash.modules.module_coords import Fragment, elemstonuccharges
from ash.functions.functions_general import ashexit, BC, blankline, listdiff, print_time_rel,printdebug,print_line_with_mainheader,writelisttofile,print_if_level
import ash.settings_ash
from ash.modules.module_MM import coulombcharge

# QM/MM theory object.
# Required at init: qm_theory and qmatoms and fragment

class QMMMTheory:
    def __init__(self, qm_theory=None, qmatoms=None, fragment=None, mm_theory=None, charges=None,
                embedding="elstat", printlevel=2, numcores=1, actatoms=None, frozenatoms=None, excludeboundaryatomlist=None,
                unusualboundary=False, openmm_externalforce=False, TruncatedPC=False, TruncPCRadius=55, TruncatedPC_recalc_iter=50,
                qm_charge=None, qm_mult=None, chargeboundary_method="shift", exit_after_customexternalforce_update=False,
                dipole_correction=True, linkatom_method='simple', linkatom_simple_distance=None,
                linkatom_ratio=0.723, linkatom_type='H',
                update_QMregion_charges=False, dipole_shift=0.15,
                drude_scf_tolerance=1.0e-5, drude_scf_maxiter=100):

        module_init_time = time.time()
        timeA = time.time()
        print_line_with_mainheader("QM/MM Theory")

        # Check for necessary keywords
        if qm_theory is None or qmatoms is None:
            print("Error: QMMMTheory requires defining: qm_theory, qmatoms, fragment")
            ashexit()
        # If fragment object has not been defined
        if fragment is None:
            print("fragment= keyword has not been defined for QM/MM. Exiting")
            ashexit()

        # Defining charge/mult of QM-region
        self.qm_charge = qm_charge
        self.qm_mult = qm_mult

        # Indicate that this is a hybrid QM/MM type theory
        self.theorytype = "QM/MM"
        self.theorynamelabel="QMMMTheory"

        # External force energy. Zero except when using openmm_externalforce
        self.extforce_energy = 0.0
        # Subtractive corrections that might be defined later on
        # Added due to pbcmm-elstat
        self.subtractive_correction_E =0.0
        self.subtractive_correction_G = np.zeros((len(fragment.coords), 3))

        # update_QMregion_charges
        # After each QM-region calculation, the charges of the QM-region may have been calculated
        # These charges can be used to update the charges of the whole system. Only used for mechanical embedding
        self.update_QMregion_charges=update_QMregion_charges

        # Linkatoms False by default. Later checked.
        self.linkatoms = False
        # Keep boundary data defined even when the QM region has no covalent
        # boundary. Boundary correction methods such as RCD then become no-ops.
        self.MMboundarydict = {}
        self.MMboundary_indices = []
        self.MMboundary_counts = np.array([], dtype=int)

        # Linkatom method strategy to determine linkatom position or QM-L distance
        self.linkatom_type=linkatom_type # Usually 'H'
        self.linkatom_method = linkatom_method # Options: 'simple' or 'ratio'
        self.linkatom_simple_distance = linkatom_simple_distance # For method simple, Default 1.09 Angstrom
        # For method ratio. see https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9314059/
        self.linkatom_ratio=linkatom_ratio

        if self.linkatom_method == "simple":
            self.linkatom_forceproj_method="adv"
        elif self.linkatom_method == "ratio":
            self.linkatom_forceproj_method="lever"


        # Counter for how often QMMMTheory.run is called
        self.runcalls = 0

        # Whether we are using OpenMM custom external forces or not
        # NOTE: affects runmode
        self.openmm_externalforce = openmm_externalforce

        self.exit_after_customexternalforce_update=exit_after_customexternalforce_update

        # Theory level definitions
        self.printlevel=printlevel
        self.qm_theory=qm_theory
        self.qm_theory_name = self.qm_theory.__class__.__name__
        self.mm_theory=mm_theory
        self.mm_theory_name = self.mm_theory.__class__.__name__
        if self.mm_theory_name == "str":
            self.mm_theory_name="None"

        print("QM-theory:", self.qm_theory_name)
        print("MM-theory:", self.mm_theory_name)

        self.fragment=fragment
        self.coords=fragment.coords
        self.elems=fragment.elems
        self.connectivity=fragment.connectivity

        self.excludeboundaryatomlist=excludeboundaryatomlist
        self.unusualboundary = unusualboundary

        # Region definitions
        self.allatoms=list(range(0,len(self.elems)))
        print("All atoms in fragment:", len(self.allatoms))
        self.num_allatoms=len(self.allatoms)

        # Sorting qmatoms list making sure only unique values are taken
        self.qmatoms = sorted(list(set(qmatoms)))
        #self.qmatoms = sorted(qmatoms)

        # All-atom Bool-array for whether atom-index is a QM-atom index or not
        # Used by make_QM_PC_gradient
        self.xatom_mask = np.isin(self.allatoms, self.qmatoms)
        self.sum_xatom_mask = np.sum(self.xatom_mask)

        if len(self.qmatoms) == 0:
            print("Error: List of qmatoms provided is empty. This is not allowed.")
            ashexit()
        # self.mmatoms = listdiff(self.allatoms, self.qmatoms)
        self.mmatoms = np.setdiff1d(self.allatoms, self.qmatoms)

        # FROZEN AND ACTIVE ATOM REGIONS for NonbondedTheory
        if self.mm_theory_name == "NonBondedTheory":
            #NOTE: To be looked at. actatoms and frozenatoms have no meaning in OpenMMTHeory. NonbondedTheory, however.
            if actatoms is None and frozenatoms is None:
                #print("Actatoms/frozenatoms list not passed to QM/MM object. Will do all frozen interactions in MM (expensive).")
                #print("All {} atoms active, no atoms frozen in QM/MM definition (may not be frozen in optimizer)".format(len(self.allatoms)))
                self.actatoms=self.allatoms
                self.frozenatoms=[]
            elif actatoms is not None and frozenatoms is None:
                print("Actatoms list passed to QM/MM object. Will skip all frozen interactions in MM.")
                #Sorting actatoms list
                self.actatoms = sorted(actatoms)
                self.frozenatoms = listdiff(self.allatoms, self.actatoms)
                print("{} active atoms, {} frozen atoms".format(len(self.actatoms), len(self.frozenatoms)))
            elif frozenatoms is not None and actatoms is None:
                print("Frozenatoms list passed to QM/MM object. Will skip all frozen interactions in MM.")
                self.frozenatoms = sorted(frozenatoms)
                self.actatoms = listdiff(self.allatoms, self.frozenatoms)
                print("{} active atoms, {} frozen atoms".format(len(self.actatoms), len(self.frozenatoms)))
            else:
                print("active_atoms and frozen_atoms can not be both defined")
                ashexit()

        # print("List of all atoms:", self.allatoms)
        print("QM region ({} atoms): {}".format(len(self.qmatoms),self.qmatoms))
        print("MM region ({} atoms)".format(len(self.mmatoms)))

        # Setting QM/MM qmatoms in QMtheory also (used for Spin-flipping currently)
        self.qm_theory.qmatoms = self.qmatoms

        # Setting numcores of object.
        # This will be when calling QMtheory and probably MMtheory

        # numcores-setting in QMMMTheory takes precedent
        if numcores != 1:
            self.numcores = numcores
        # If QMtheory numcores was set (and QMMMTHeory not)
        elif self.qm_theory.numcores != 1:
            self.numcores=self.qm_theory.numcores
        # Default 1 proc
        else:
            self.numcores = 1
        print("QM/MM object selected to use {} cores".format(self.numcores))

        # Embedding type: mechanical, electrostatic etc.
        self.embedding = embedding
        # Charge-boundary method
        self.chargeboundary_method=chargeboundary_method  # Options: 'chargeshift', 'rcd'

        if self.embedding.lower() == "elstat" or self.embedding.lower() == "electrostatic" or self.embedding.lower() == "electronic":
            self.embedding="elstat"
            self.PC = True
        elif self.embedding.lower() == "emle-elstat":
            print("EMLE-elstat option chosen")
            self.embedding="emle-elstat"
            self.PC = True
        elif self.embedding.lower() == "pbcmm-elstat" or self.embedding.lower() == "pbcmm-electrostatic" or self.embedding.lower() == "pbcmm-electronic":
            self.embedding="pbcmm-elstat"
            self.PC = True
            exit()
        elif self.embedding.lower() == "mechanical" or self.embedding.lower() == "mech":
            self.embedding="mech"
            self.PC = False
        elif self.embedding.lower() == "polembed_drude" or self.embedding.lower() == "drude":
            self.embedding="polembed_drude"
            self.PC = True
        else:
            print("Unknown embedding. Valid options are: elstat (synonyms: electrostatic, electronic), mech (synonym: mechanical), emle-elstat")
            ashexit()
        print("Embedding:", self.embedding)
        # Whether to do dipole correction or not
        # Note: For regular electrostatic embedding this should be True
        # Turn off for charge-shifting
        self.dipole_correction=dipole_correction
        self.dipole_shift=dipole_shift # Default shift 
        self.drude_scf_tolerance = drude_scf_tolerance
        self.drude_scf_maxiter = drude_scf_maxiter
        if (not np.isfinite(self.drude_scf_tolerance) or self.drude_scf_tolerance <= 0
                or not isinstance(self.drude_scf_maxiter, (int, np.integer))
                or isinstance(self.drude_scf_maxiter, bool) or self.drude_scf_maxiter < 1):
            raise ValueError("drude_scf_tolerance and drude_scf_maxiter must be positive")
        self.drude_particle_indices = []
        self.drude_site_indices = []
        self.drude_parent_by_shell = {}
        self.drude_spring_constants = []
        self.mm_point_site_indices = []
        self.virtual_site_indices = []
        self._virtual_site_context = None
        self.dipole_source_indices = []
        self.dipole_target_indices = []
        self.dipole_directions = []
        self._drude_scf_coords = None

        # The RCD charge-boundary scheme replaces the charge-shift scheme and its dipole
        # correction, so dipole_correction has no effect when chargeboundary_method is rcd
        if self.chargeboundary_method == "rcd" and self.dipole_correction is True:
            print(BC.WARNING,"Warning: dipole_correction is True while chargeboundary_method is 'rcd'.",BC.END)
            print(BC.WARNING,"The RCD scheme does not use the dipole correction, so the dipole_correction option is ignored here.",BC.END)

        # Whether MM-shifted performed or not. Will be set to True by self.ShiftMMCharges
        self.chargeshifting_done=False

        # if atomcharges are not passed to QMMMTheory object, get them from MMtheory (that should have defined then)
        if charges is None:
            print("No atomcharges list passed to QMMMTheory object")
            self.charges=[]
            if self.mm_theory_name == "OpenMMTheory":
                print("Getting system charges from OpenMM object")
                self.charges = mm_theory.charges
            elif self.mm_theory_name == "NonBondedTheory":
                print("Getting system charges from NonBondedTheory object")
                #Todo: normalize charges vs atom_charges
                self.charges=mm_theory.atom_charges

            else:
                print("Unrecognized MM theory for QMMMTheory")
                ashexit()
        else:
            print("Reading in charges")
            if len(charges) != len(fragment.atomlist):
                print(BC.FAIL,"Number of charges not matching number of fragment atoms. Exiting.",BC.END)
                ashexit()
            self.charges=charges

            # Update charges in mm_theory if defined (molcrys allows mm_theory to be None)
            if self.mm_theory is not None:
                self.mm_theory.update_charges(self.fragment.allatoms,self.charges)

        if len(self.charges) == 0:
            print("No charges present in QM/MM object. Exiting...")
            ashexit()

        # Flag to check whether QMCharges have been zeroed in self.charges_qmregionzeroed list
        self.QMChargesZeroed=False

        # CHARGES DEFINED FOR OBJECT:
        # Self.charges are original charges that are defined above (on input, from OpenMM or from NonBondedTheory)
        # self.charges_qmregionzeroed is self.charges but with 0-value for QM-atoms
        # self.pointcharges are pointcharges that the QM-code will see (dipole-charges, no zero-valued charges etc)
        # Length of self.charges: system size
        # Length of self.charges_qmregionzeroed: system size
        # Length of self.pointcharges: unknown. does not contain zero-valued charges (e.g. QM-atoms etc.), contains dipole-charges

        # self.charges_qmregionzeroed will have QM-charges zeroed (but not removed)
        self.charges_qmregionzeroed = []

        # Discover Drude sites before detecting covalent QM/MM boundaries. A
        # Drude shell is a point-charge degree of freedom, not a bonded atom.
        if self.embedding.lower() == "polembed_drude":
            self._prepare_drude_embedding()

        # Self.pointcharges are pointcharges that the QM-program will see (but not the MM program)
        # They have QM-atoms zeroed, zero-charges removed, dipole-charges added etc.
        # Defined later
        self.pointcharges = []

        # Truncated PC-region option
        self.TruncatedPC = TruncatedPC
        self.TruncPCRadius = TruncPCRadius
        self.TruncatedPCcalls = 0
        self.TruncatedPC_recalc_flag = False
        self.TruncatedPC_recalc_iter = TruncatedPC_recalc_iter

        if self.TruncatedPC is True:
            print("Truncated PC approximation in QM/MM is active.")
            print("TruncPCRadius:", self.TruncPCRadius)
            print("TruncPC Recalculation iteration:", self.TruncatedPC_recalc_iter)

        # If MM THEORY (not just pointcharges)
        if mm_theory is not None:

            # Sanity check. Same number of atoms in fragment and MM object ?
            if fragment.numatoms != mm_theory.numatoms:
                print("")
                print(BC.FAIL,"Number of atoms in fragment ({}) and MMtheory object differ ({})".format(fragment.numatoms,mm_theory.numatoms),BC.END)
                print(BC.FAIL,"This does not make sense. Check coordinates and forcefield files. Exiting...", BC.END)
                ashexit()

            # Update: Tolerance modification to make sure we definitely catch connected atoms and get QM-MM boundary right.
            # Scale=1.0 and tol=0.1 fails for S-C bond in rubredoxin from a classical MD run
            # Bumping up a bit here.
            # 21 Sep 2023. bumping from +0.1 to +0.2. C-C bond in lysine failed
            conn_scale = ash.settings_ash.settings_dict["scale"]
            conn_tolerance = ash.settings_ash.settings_dict["tol"]+0.2

            # If QM-MM boundary issue and ASH exits then printing QM-coordinates is useful
            print("QM-region coordinates (before linkatoms):")
            ash.modules.module_coords.print_coords_for_atoms(self.coords, self.elems, self.qmatoms, labels=self.qmatoms)
            print()
            boundary_coords = self._coords_for_boundary_detection(self.coords)
            self.boundaryatoms = ash.modules.module_coords.get_boundary_atoms(self.qmatoms, boundary_coords, self.elems, conn_scale,
                conn_tolerance, excludeboundaryatomlist=self.excludeboundaryatomlist, unusualboundary=self.unusualboundary)
            if len(self.boundaryatoms) >0:
                print("Found covalent QM-MM boundary. Linkatoms option set to True")
                print("Linkatom_method:", self.linkatom_method)
                print("Linkatom forceprojection:", self.linkatom_forceproj_method)
                print("Boundaryatoms (QM:MM pairs):", self.boundaryatoms)
                print("Note: used connectivity settings, scale={} and tol={} to determine boundary.".format(conn_scale,conn_tolerance))
                self.linkatoms = True
                print("Linkatom_forceprojection_method:", self.linkatom_forceproj_method)
                # Get MM boundary information. Stored as self.MMboundarydict
                self.get_MMboundary(conn_scale,conn_tolerance)
            else:
                print("No covalent QM-MM boundary. Linkatoms and dipole_correction options set to False")
                self.linkatoms=False
                self.dipole_correction=False

            if self.mm_theory_name == "OpenMMTheory":
                # Removing possible QM atom constraints in OpenMMTheory
                # Will only apply when running OpenMM_Opt or OpenMM_MD
                self.mm_theory.remove_constraints_for_atoms(self.qmatoms)

                # Remove bonded interactions in MM part. Only in OpenMM. Assuming they were never defined in NonbondedTheory
                # Applies to both elstat and mech embedding.
                print("Removing bonded terms for QM-region in MMtheory")
                self.mm_theory.modify_bonded_forces(self.qmatoms)

                # Adding exceptions for nonbonded QM atoms. Will ignore QM-QM Coulomb and QM-QM LJ interactions.
                # Applies to both elstat and mech embedding.
                # NOTE: For QM-MM elstat interactions Coulomb charges are zeroed below (update_charges and delete_exceptions)
                print("Removing nonbonded terms for QM-region in MMtheory (QM-QM interactions)")
                self.mm_theory.addexceptions(self.qmatoms)

            ########################
            # CHANGE CHARGES
            ########################
            # Keeping self.charges as originally defined.
            # Setting QM charges to 0 since electrostatic embedding
            # and Charge-shift QM-MM boundary

            # Zero QM charges for electrostatic embedding
            if self.embedding.lower() == "elstat" or self.embedding.lower() == "emle-elstat":
                print("Charges of QM atoms set to 0 (since Electrostatic Embedding):")
                self.ZeroQMCharges() #Modifies self.charges_qmregionzeroed
                # Updating charges in MM object.
                self.mm_theory.update_charges(self.qmatoms,[0.0 for i in self.qmatoms])

                # Also removing QM-MM Coulomb interaction exceptions in OpenMM
                if self.mm_theory_name == "OpenMMTheory":
                    # Deleting Coulomb exception interactions involving QM and MM atoms
                    self.mm_theory.delete_exceptions(self.qmatoms)

            elif self.embedding.lower() == "polembed_drude":
                print("Drude polarizable embedding enabled.")
                self.ZeroQMCharges() #Modifies self.charges_qmregionzeroed
                if self.mm_theory_name == "OpenMMTheory":
                    self.mm_theory.update_charges(self.qmatoms, [0.0 for _ in self.qmatoms])
                    self.mm_theory.delete_exceptions(self.qmatoms)
            elif self.embedding.lower() == "pbcmm-elstat":
                print("PBC Electrostatic embedding enabled.")
                print("This means that QM-atoms will be zeroed for QM-MM interactions calculated by QM program")
                print("But MM program will have charged defined for QM-region")
                self.ZeroQMCharges() #Modifies self.charges_qmregionzeroed
                exit()

                # TODO: Exceptions
                # Note: possible to set QM-charges to something specific: Mulliken, ESP
                # specialQMcharges = [something]
                # self.mm_theory.update_charges(self.qmatoms,specialQMcharges)

            # Printing charges: all or only QM
            if self.printlevel > 2:
                for i in self.allatoms:
                    if i in self.qmatoms:
                        if self.embedding.lower() == "elstat":
                            print("QM atom {} ({}) charge: {}".format(i, self.elems[i], self.charges_qmregionzeroed[i]))
                        else:
                            print("QM atom {} ({}) charge: {}".format(i, self.elems[i], self.charges[i]))
                    else:
                        if self.printlevel > 3:
                            print("MM atom {} ({}) charge: {}".format(i, self.elems[i], self.charges_qmregionzeroed[i]))
            blankline()
        else:
            # Case: No actual MM theory but we still want to zero charges for QM elstat embedding calculation
            # TODO: Remove option for no MM theory or keep this ??
            if self.embedding.lower() == "elstat":
                self.ZeroQMCharges() #Modifies self.charges_qmregionzeroed
            self.linkatoms=False
            self.dipole_correction=False
        print_time_rel(module_init_time, modulename='QM/MM object creation', currprintlevel=self.printlevel, moduleindex=3)


    # From QM1:MM1 boundary dict, get MM1:MMx boundary dict (atoms connected to MM1)
    def _coords_for_boundary_detection(self, coords):
        """Return coordinates with MM charge-only sites excluded from bonding."""
        if self.embedding.lower() != "polembed_drude" or not self.mm_point_site_indices:
            return coords
        boundary_coords = np.array(coords, copy=True)
        boundary_coords[self.mm_point_site_indices] = 1.0e9
        return boundary_coords

    def get_MMboundary(self,scale,tol):
        timeA=time.time()
        # if boundarydict is not empty we need to zero MM1 charge and distribute charge from MM1 atom to MM2,MM3,MM4
        #Creating dictionary for each MM1 atom and its connected atoms: MM2-4
        self.MMboundarydict={}
        for (QM1atom,MM1atom) in self.boundaryatoms.items():
            if isinstance(MM1atom,list):
                for mat in MM1atom:
                    connatoms = ash.modules.module_coords.get_connected_atoms(
                        self._coords_for_boundary_detection(self.coords), self.elems, scale, tol, mat)
                    #Deleting QM-atom from connatoms list
                    connatoms.remove(QM1atom)
                    self.MMboundarydict[mat] = connatoms
            # OLD: should never apply anymore, we always have a list
            # TODO: delete
            else:
                connatoms = ash.modules.module_coords.get_connected_atoms(
                    self._coords_for_boundary_detection(self.coords), self.elems, scale, tol, MM1atom)
                # Deleting QM-atom from connatoms list
                connatoms.remove(QM1atom)
                self.MMboundarydict[MM1atom] = connatoms

        # Used by ShiftMMCharges
        self.MMboundary_indices = list(self.MMboundarydict.keys())
        self.MMboundary_counts = np.array([len(self.MMboundarydict[i]) for i in self.MMboundary_indices])

        print("")
        print("MM boundary (MM1:MMx pairs):", self.MMboundarydict)
        print_time_rel(timeA, modulename="get_MMboundary")
    # Set QMcharges to Zero and shift charges at boundary
    #TODO: Add both L2 scheme (delete whole charge-group of M1) and charge-shifting scheme (shift charges to Mx atoms and add dipoles for each Mx atom)

    def ZeroQMCharges(self):
        timeA=time.time()
        print("Setting QM charges to Zero")
        # Looping over charges and setting QM atoms to zero
        # 1. Copy charges to charges_qmregionzeroed
        self.charges_qmregionzeroed=copy.copy(self.charges)
        # 2. change charge for QM-atom
        for i, c in enumerate(self.charges_qmregionzeroed):
            # Setting QMatom charge to 0
            if i in self.qmatoms:
                self.charges_qmregionzeroed[i] = 0.0
        # 3. Flag that this has been done
        self.QMChargesZeroed = True
        print_time_rel(timeA, modulename="ZeroQMCharges")

    def RCD_shifting_prep(self, charges_qmregionzeroed):

        # Extract charges for MM boundary atoms
        MM1_charges = [self.charges[i] for i in self.MMboundary_indices]

        # RCD_shifting_prep: index the FULL array, compress at the end
        pc = np.array(charges_qmregionzeroed, dtype=float)
        pc[self.MMboundary_indices] = 0.0
        extra = []
        for (MM1, MMx), fract in zip(self.MMboundarydict.items(), MM1_charges / self.MMboundary_counts):
            for i in MMx:
                pc[i] -= fract
                extra.append(2.0 * fract)
        return np.append(pc[self.mmatoms], extra), extra

    def oldRCD_shifting_prep(self, charges_qmregionzeroed):
        timeA=time.time()
        if self.printlevel > 1:
            print("Shifting MM charges at QM/MM boundary by RCD.")
        # Convert lists to NumPy arrays for faster computations
        pointcharges = np.array(charges_qmregionzeroed)
        self.charges = np.array(self.charges)
        # Extract charges for MM boundary atoms
        MM1_charges = self.charges[self.MMboundary_indices]
        # Set charges of MM boundary atoms to 0
        pointcharges[self.MMboundary_indices] = 0.0
        # Calculate charge fractions to distribute
        MM1charge_fract = MM1_charges / self.MMboundary_counts

        # Only keep pointcharges for PC region
        pointcharges=[pointcharges[x] for x in self.mmatoms]

        # Distribute charge fractions to neighboring MM atoms
        RCD_additional_charges=[]
        for MM1index, MM2indices, fract in zip(self.MMboundarydict.keys(), self.MMboundarydict.values(), MM1charge_fract):
            newfract = fract*2 #q0*2
            # Looping over MM2 atoms
            for i in MM2indices:
                # RC/RCD: Instead of adding the M1 charge to the M2 atoms we create new RC/RCD sites
                pointcharges = np.append(pointcharges,newfract)
                RCD_additional_charges.append(newfract)
                # RCD: Reduce the MM2 charge by q0
                pointcharges[i] -= fract
            # print("RCD-modified pointcharges:", pointcharges)
        self.chargeshifting_done=True

        print_time_rel(timeA, modulename="RCD_shifting_prep", currprintlevel=self.printlevel, currthreshold=1)
        return pointcharges, RCD_additional_charges

    def RCD_shifting_update(self, used_mmcoords, fullcoords):
        timeA = time.time()
        if self.printlevel > 1:
            print("Adding updated RCD charges at QM/MM boundary by RCD.")

        # RCD_shifting_update: accumulate all sites
        sites = [(fullcoords[i] + fullcoords[MM1]) / 2.0 for MM1, MMx in self.MMboundarydict.items() for i in MMx]
        if not sites:
            return np.asarray(used_mmcoords)
        return np.append(used_mmcoords, np.array(sites), axis=0)

    def ShiftMMCharges(self):
        if self.chargeshifting_done is False:
            self.ShiftMMCharges_new2()
        else:
            print("Charge shifting already done. Using previous charges")
    #TODO: Delete old version below
    def ShiftMMCharges_old(self):
        timeA=time.time()
        if self.printlevel > 1:
            print("Shifting MM charges at QM-MM boundary.")
        # print("len self.charges_qmregionzeroed: ", len(self.charges_qmregionzeroed))
        # print("len self.charges: ", len(self.charges))

        # Create self.pointcharges list
        self.pointcharges=copy.copy(self.charges_qmregionzeroed)

        # Looping over charges and setting QM/MM1 atoms to zero and shifting charge to neighbouring atoms
        for i, c in enumerate(self.pointcharges):

            # If index corresponds to MMatom at boundary, set charge to 0 (charge-shifting
            if i in self.MMboundarydict.keys():
                MM1charge = self.charges[i]
                # print("MM1atom charge: ", MM1charge)
                self.pointcharges[i] = 0.0
                # MM1 charge fraction to be divided onto the other MM atoms
                MM1charge_fract = MM1charge / len(self.MMboundarydict[i])
                # print("MM1charge_fract :", MM1charge_fract)

                # Putting the fractional charge on each MM2 atom
                for MMx in self.MMboundarydict[i]:
                    self.pointcharges[MMx] += MM1charge_fract
        self.chargeshifting_done=True
        print_time_rel(timeA, modulename="ShiftMMCharges-old", currprintlevel=self.printlevel, currthreshold=1)

    def ShiftMMCharges_new(self):
        timeA=time.time()
        if self.printlevel > 1:
            print("new. Shifting MM charges at QM-MM boundary.")
        # Convert lists to NumPy arrays for faster computations
        self.pointcharges = np.array(self.charges_qmregionzeroed)
        for i, c in enumerate(self.pointcharges):
            if i in self.MMboundarydict:
                MM1charge = self.charges[i]
                self.pointcharges[i] = 0.0
                # Calculate MM1 charge fraction to be divided onto the other MM atoms
                MM1charge_fract = MM1charge / len(self.MMboundarydict[i])
                # Distribute charge fraction to neighboring MM atoms
                self.pointcharges[list(self.MMboundarydict[i])] += MM1charge_fract
        self.chargeshifting_done=True
        print_time_rel(timeA, modulename="ShiftMMCharges-new", currprintlevel=self.printlevel, currthreshold=1)
        return
    def ShiftMMCharges_new2(self):
        timeA=time.time()
        if self.printlevel > 1:
            print("new. Shifting MM charges at QM-MM boundary.")

        # Convert lists to NumPy arrays for faster computations
        print_time_rel(timeA, modulename="x0", currprintlevel=self.printlevel, currthreshold=1)
        self.pointcharges = np.array(self.charges_qmregionzeroed)
        self.charges=np.array(self.charges)

        print_time_rel(timeA, modulename="x1", currprintlevel=self.printlevel, currthreshold=1)
        for MM1, MMx in self.MMboundarydict.items():
            # A CHARMM Drude shell is a separate charge at a displaced site.
            # Shift it with its parent boundary atom, otherwise it can sit on
            # the QM link atom and produce a singular point-charge field.
            boundary_sites = [MM1]
            if self.embedding.lower() == "polembed_drude":
                boundary_sites.extend(
                    shell for shell, parent in self.drude_parent_by_shell.items()
                    if parent == MM1)
            group_charge = float(np.sum(self.charges[boundary_sites]))
            self.pointcharges[boundary_sites] = 0.0
            fraction = group_charge / len(MMx)
            self.pointcharges[list(MMx)] += fraction

        self.chargeshifting_done=True
        print_time_rel(timeA, modulename="ShiftMMCharges-new2", currprintlevel=self.printlevel, currthreshold=1)
        return

    # Create dipole charge (twice) for each MM2 atom that gets fraction of MM1 charge
    def get_dipole_charge(self,delq,direction,mm1index,mm2index,current_coords, shift=0.15):
        # oldMM_distance = ash.modules.module_coords.distance_between_atoms(fragment=self.fragment,
        #                                                               atoms=[mm1index, mm2index])
        # Coordinates and distance
        mm1coords=np.array(current_coords[mm1index])
        mm2coords=np.array(current_coords[mm2index])
        MM_distance = ash.modules.module_coords.distance(mm1coords,mm2coords) # Distance between MM1 and MM2

        # Normalize vector
        def vnorm(p1):
            r = math.sqrt((p1[0]*p1[0])+(p1[1]*p1[1])+(p1[2]*p1[2]))
            v1=np.array([p1[0] / r, p1[1] / r, p1[2] /r])
            return v1
        diffvector = mm2coords-mm1coords
        normdiffvector = vnorm(diffvector)

        # Dipole
        d = delq*2.5
        # Charge (abs value)
        q0 = 0.5 * d / shift
        # Actual shift
        shift = direction * shift * ( MM_distance / 2.5 )
        # Position
        pos = mm2coords+np.array((shift*normdiffvector))
        # Returning charge with sign based on direction and position
        # Return coords as regular list
        return -q0*direction,list(pos)

    def SetDipoleCharges(self,current_coords):
        checkpoint=time.time()
        if self.printlevel > 1:
            print("Adding extra charges to preserve dipole moment for charge-shifting")
            print("MMboundarydict:", self.MMboundarydict)
        # Adding 2 dipole pointcharges for each MM2 atom
        self.dipole_charges = []
        self.dipole_coords = []
        self.dipole_source_indices = []
        self.dipole_target_indices = []
        self.dipole_directions = []


        for MM1,MMx in self.MMboundarydict.items():
            boundary_sites = [MM1]
            if self.embedding.lower() == "polembed_drude":
                boundary_sites.extend(
                    shell for shell, parent in self.drude_parent_by_shell.items()
                    if parent == MM1)
            for source in boundary_sites:
                source_charge = self.charges[source] / len(MMx)
                for MM in MMx:
                    q_d1, pos_d1 = self.get_dipole_charge(source_charge, 1, source, MM,
                                                          current_coords, shift=self.dipole_shift)
                    q_d2, pos_d2 = self.get_dipole_charge(source_charge, -1, source, MM,
                                                          current_coords, shift=self.dipole_shift)
                    self.dipole_charges.extend((q_d1, q_d2))
                    self.dipole_coords.extend((pos_d1, pos_d2))
                    self.dipole_source_indices.extend((source, source))
                    self.dipole_target_indices.extend((MM, MM))
                    self.dipole_directions.extend((1, -1))
        print_time_rel(checkpoint, modulename='SetDipoleCharges', moduleindex=3, currprintlevel=self.printlevel, currthreshold=2)

    # Reasonably efficient version (this dominates QM/MM gradient prepare)
    #def make_QM_PC_gradient_old(self):
    #    self.QM_PC_gradient = np.zeros((len(self.allatoms), 3))
    #    qmatom_indices = np.where(np.isin(self.allatoms, self.qmatoms))[0]
    #    pcatom_indices = np.where(~np.isin(self.allatoms, self.qmatoms))[0] # ~ is NOT operator in numpy
    #    self.QM_PC_gradient[qmatom_indices] = self.QMgradient_wo_linkatoms[:len(qmatom_indices)]
    #    self.QM_PC_gradient[pcatom_indices] = self.PCgradient[:len(pcatom_indices)]
    #    return

    # Faster version. Also, uses precalculated mask.
    def make_QM_PC_gradient(self):
        self.QM_PC_gradient[self.xatom_mask] = self.QMgradient_wo_linkatoms
        num_realatoms = self.num_allatoms - self.sum_xatom_mask
        self.QM_PC_gradient[~self.xatom_mask] = self.PCgradient[:num_realatoms]

        # Adding dipole charges to gradient if they exist
        if self.linkatoms is True and self.PCgradient is not None:
                extra = np.asarray(self.PCgradient)[num_realatoms:]
                k = 0
                if self.chargeboundary_method == "shift" and self.dipole_correction is True:
                    # Each site is x_target+c*(x_target-x_source). Explicit
                    # source/target order also handles multiple Drude sources.
                    for k, (source, target, direction) in enumerate(zip(
                            self.dipole_source_indices, self.dipole_target_indices,
                            self.dipole_directions)):
                        c = direction * self.dipole_shift / 2.5
                        g = extra[k]
                        self.QM_PC_gradient[target] += (1.0 + c) * g
                        self.QM_PC_gradient[source] += -c * g
                elif self.chargeboundary_method == "rcd":
                    # RC sites: pos = (x_MM1 + x_MMx)/2
                    for MM1, MMx in self.MMboundarydict.items():
                        for MM in MMx:
                            g = extra[k]; k += 1
                            self.QM_PC_gradient[MM]  += 0.5 * g
                            self.QM_PC_gradient[MM1] += 0.5 * g
        return
    # make_QM_PC_gradient=make_QM_PC_gradient_optimized
    # TruncatedPCfunction control flow for pointcharge field passed to QM program
    def TruncatedPCfunction(self, used_qmcoords):
        self.TruncatedPCcalls+=1
        print("TruncatedPC approximation!")
        if self.TruncatedPCcalls == 1 or self.TruncatedPCcalls % self.TruncatedPC_recalc_iter == 0:
            self.TruncatedPC_recalc_flag=True
            # print("This is first QM/MM run. Will calculate Full-Trunc correction in this step")
            print(f"This is QM/MM run no. {self.TruncatedPCcalls}.  Will calculate Full-Trunc correction in this step")
            # Origin coords point is center of QM-region
            origincoords=ash.modules.module_coords.get_centroid(used_qmcoords)
            # Determine the indices associated with the truncated PC field once
            self.determine_truncatedPC_indices(origincoords)
            print("Truncated PC-region size: {} charges".format(len(self.truncated_PC_region_indices)))
            # Saving full PCs and coords for 1st iteration
            # NOTE: Here using self.pointcharges_original (set by runprep)
            # since self.pointcharges may be truncated-version from last iter
            self.pointcharges_full = copy.copy(self.pointcharges_original)
            self.pointchargecoords_full = copy.copy(self.pointchargecoords)

            # Determining truncated PC-field
            self.pointcharges=[self.pointcharges_full[i] for i in self.truncated_PC_region_indices]
            self.pointchargecoords=np.take(self.pointchargecoords_full, self.truncated_PC_region_indices, axis=0)
        else:
            self.TruncatedPC_recalc_flag=False
            print("This is QM/MM run no. {}. Using approximate truncated PC field: {} charges".format(self.TruncatedPCcalls,len(self.truncated_PC_region_indices)))
            # NOTE: Here taking 1st-iter full PCs (values have not changed during opt/md)
            self.pointcharges = [self.pointcharges_full[i] for i in self.truncated_PC_region_indices]
            # NOTE: Here taking from CURRENT full pointchargecoords (not old full from step 1) since coords have changed
            self.pointchargecoords = np.take(self.pointchargecoords, self.truncated_PC_region_indices, axis=0)

    # Determine truncated PC field indices based on initial coordinates
    # Coordinates and charges for each Opt cycle defined later.
    def determine_truncatedPC_indices(self,origincoords):
        region_indices=[]
        for index,allc in enumerate(self.pointchargecoords):
            dist=ash.modules.module_coords.distance(origincoords,allc)
            if dist < self.TruncPCRadius:
                region_indices.append(index)
        # Only unique and sorting:
        self.truncated_PC_region_indices = np.unique(region_indices).tolist()
        # Removing dipole charges also (end of list)

    def oldcalculate_truncPC_gradient_correction(self,QMgradient_full, PCgradient_full, QMgradient_trunc, PCgradient_trunc):
        #Correction for QM-atom gradient
        self.original_QMcorrection_gradient=np.zeros((len(QMgradient_full)-self.num_linkatoms, 3))
        #Correction for PC gradient
        self.original_PCcorrection_gradient=np.zeros((len(PCgradient_full), 3))

        for i in range(0,len(QMgradient_full)-self.num_linkatoms):
            #print("QM index:", i)
            qmfullgrad=QMgradient_full[i]
            qmtruncgrad=QMgradient_trunc[i]
            #print("qmfullgrad:", qmfullgrad)
            #print("qmtruncgrad:", qmtruncgrad)
            qmdifference=qmfullgrad-qmtruncgrad
            #print("qmdifference:", qmdifference)
            self.original_QMcorrection_gradient[i] = qmdifference
        count=0
        for i in range(0,len(PCgradient_full)):
            if i in self.truncated_PC_region_indices:
                #print("TruncPC index:", i)
                pcfullgrad=PCgradient_full[i]
                pctruncgrad=PCgradient_trunc[count]
                #print("pcfullgrad:", pcfullgrad)
                #print("pctruncgrad:", pctruncgrad)
                difference=pcfullgrad-pctruncgrad
                #print("difference:", difference)
                self.original_PCcorrection_gradient[i] = difference
                count+=1
            else:
                # Keep original full contribution
                self.original_PCcorrection_gradient[i] = PCgradient_full[i]
        return
    #New more efficient version
    def calculate_truncPC_gradient_correction(self, QMgradient_full, PCgradient_full, QMgradient_trunc, PCgradient_trunc):
        # QM part
        qm_difference = QMgradient_full[:len(QMgradient_full)-self.num_linkatoms] - QMgradient_trunc[:len(QMgradient_full)-self.num_linkatoms]
        self.original_QMcorrection_gradient = qm_difference
        # PC part
        truncated_indices = np.array(self.truncated_PC_region_indices)
        pc_difference = np.zeros((len(PCgradient_full), 3))
        pc_difference[truncated_indices] = PCgradient_full[truncated_indices] - PCgradient_trunc
        pc_difference[~np.isin(np.arange(len(PCgradient_full)), truncated_indices)] = PCgradient_full[~np.isin(np.arange(len(PCgradient_full)), truncated_indices)]
        self.original_PCcorrection_gradient = pc_difference
        return

    #This updates the calculated truncated PC gradient to be full-system gradient
    #by combining with the original 1st step correction
    def oldTruncatedPCgradientupdate(self,QMgradient_wo_linkatoms,PCgradient):

        #QM part
        newQMgradient_wo_linkatoms = QMgradient_wo_linkatoms + self.original_QMcorrection_gradient
        #PC part
        new_full_PC_gradient=np.zeros((len(self.original_PCcorrection_gradient), 3))
        count=0
        for i in range(0,len(new_full_PC_gradient)):
            if i in self.truncated_PC_region_indices:
                #Now updating with gradient from active region
                new_full_PC_gradient[i] = self.original_PCcorrection_gradient[i] + PCgradient[count]
                count+=1
            else:
                new_full_PC_gradient[i] = self.original_PCcorrection_gradient[i]
        return newQMgradient_wo_linkatoms, new_full_PC_gradient

    def TruncatedPCgradientupdate(self, QMgradient_wo_linkatoms, PCgradient):
        newQMgradient_wo_linkatoms = QMgradient_wo_linkatoms + self.original_QMcorrection_gradient

        new_full_PC_gradient = np.copy(self.original_PCcorrection_gradient)
        new_full_PC_gradient[self.truncated_PC_region_indices] += PCgradient

        return newQMgradient_wo_linkatoms, new_full_PC_gradient

    def set_numcores(self, numcores):
        print(f"Setting new numcores {numcores}for QMtheory and MMtheory")
        self.qm_theory.set_numcores(numcores)
        self.mm_theory.set_numcores(numcores)
    # Method to grab dipole moment from outputfile (assumes run has been executed)
    def get_dipole_moment(self):
        try:
            print("Grabbing dipole moment from QM-part of QM/MM theory.")
            dipole = self.qm_theory.get_dipole_moment()
        except:
            print("Error: Could not grab dipole moment from QM-part of QM/MM theory.")
        return dipole
    # Method to polarizability from outputfile (assumes run has been executed)
    def get_polarizability_tensor(self):
        try:
            print("Grabbing polarizability from QM-part of QM/MM theory.")
            polarizability = self.qm_theory.get_polarizability_tensor()
        except:
            print("Error: Could not grab polarizability from QM-part of QM/MM theory.")
        return polarizability
    # General run
    def run(self, current_coords=None, elems=None, Grad=False, numcores=1, exit_after_customexternalforce_update=False, label=None, charge=None, mult=None,
            current_MM_coords=None, MMcharges=None, qm_elems=None, PC=None, mm_elems=None):

        if self.printlevel >= 2:
            print(BC.WARNING, BC.BOLD, "------------RUNNING QM/MM MODULE-------------", BC.END)
            print("QM Module:", self.qm_theory_name)
            print("MM Module:", self.mm_theory_name)

        # exit_after_customexternalforce_update can be enabled both at runtime and by initialization
        if self.exit_after_customexternalforce_update is True:
            exit_after_customexternalforce_update=self.exit_after_customexternalforce_update

        # OPTION: QM-region charge/mult from QMMMTheory definition
        # If qm_charge/qm_mult defined then we use. Otherwise charge/mult may have been defined by jobtype-function and passed on via run
        if self.qm_charge is not None:
            if self.printlevel > 1:
                print("Charge provided from QMMMTheory object: ", self.qm_charge)
            charge = self.qm_charge
        if self.qm_mult is not None:
            if self.printlevel > 1:
                print("Mult provided from QMMMTheory object: ", self.qm_mult)
            mult = self.qm_mult

        # Checking if charge and mult has been provided. Exit if not.
        if charge is None or mult is None:
            print(BC.FAIL, "Error. charge and mult has not been defined for QMMMTheory.run method", BC.END)
            ashexit()

        if self.printlevel >1 :
            print("QM-region Charge: {} Mult: {}".format(charge,mult))

        if self.embedding.lower() == "mech":
            return self.mech_run(current_coords=current_coords, elems=elems, Grad=Grad, numcores=numcores, exit_after_customexternalforce_update=exit_after_customexternalforce_update,
                label=label, charge=charge, mult=mult)
        elif self.embedding.lower() == "elstat":
            return self.elstat_run(current_coords=current_coords, elems=elems, Grad=Grad, numcores=numcores, exit_after_customexternalforce_update=exit_after_customexternalforce_update,
                label=label, charge=charge, mult=mult)
        elif self.embedding.lower() == "emle-elstat":
            # Skipping QM-program pointcharge-embedding and computing using EMLE instead
            return self.elstat_run(current_coords=current_coords, elems=elems, Grad=Grad, numcores=numcores, exit_after_customexternalforce_update=exit_after_customexternalforce_update,
                label=label, charge=charge, mult=mult, use_emle=True)
        elif self.embedding.lower() == "pbcmm-elstat":
            # Things should be the same except QM-charges have not been zeroed in MM-program
            # MM-program thus double-counts (SR QM-QM and SR QM-MM) and we need subtractive corrections
            return self.elstat_run(current_coords=current_coords, elems=elems, Grad=Grad, numcores=numcores, exit_after_customexternalforce_update=exit_after_customexternalforce_update,
                label=label, charge=charge, mult=mult)
        elif self.embedding.lower() == "polembed_drude":
            if self.openmm_externalforce is True or exit_after_customexternalforce_update is True:
                raise NotImplementedError("Drude embedding cannot be combined with openmm_externalforce mode")
            if self.TruncatedPC is True:
                raise NotImplementedError("Drude embedding currently requires the full point-charge field")
            return self.drude_scf_run(current_coords=current_coords, elems=elems, Grad=Grad,
                numcores=numcores, label=label, charge=charge, mult=mult)
        else:
            print("Unknown embedding. Exiting")
            ashexit()

    def _prepare_drude_embedding(self):
        """Keep Drude oscillators in the MM environment and remove QM-site oscillators.

        The QM electron density replaces the classical polarizability of QM atoms.
        Drude particles attached to QM atoms therefore have to be disabled, while
        the remaining MM Drudes are variationally relaxed against the QM/MM energy.
        """
        if self.mm_theory_name != "OpenMMTheory":
            raise ValueError("embedding='drude' requires OpenMMTheory with a DrudeForce")

        import openmm

        system = self.mm_theory.system
        force_indices = [i for i, force in enumerate(system.getForces())
                         if isinstance(force, openmm.DrudeForce)]
        if not force_indices:
            raise ValueError("embedding='drude' requires an OpenMM system containing DrudeForce")

        qm_atoms = set(self.qmatoms)
        active_drudes = []
        spring_constants = {}
        qm_polarization_sites = []
        all_drude_sites = set()
        for force_index in sorted(force_indices, reverse=True):
            force = system.getForce(force_index)
            particles = [force.getParticleParameters(i) for i in range(force.getNumParticles())]
            shell_indices = {int(parameters[0]) for parameters in particles}
            all_drude_sites.update(shell_indices)
            qm_shells = shell_indices.intersection(qm_atoms)
            if qm_shells:
                raise ValueError(
                    "qmatoms must contain physical atoms, not Drude particles; "
                    f"found Drude indices in qmatoms: {sorted(qm_shells)}")
            excluded = {int(parameters[0]) for parameters in particles
                        if int(parameters[1]) in qm_atoms}
            qm_polarization_sites.extend(sorted(excluded))
            active_drudes.extend(int(parameters[0]) for parameters in particles
                                 if int(parameters[0]) not in excluded)
            for parameters in particles:
                shell_index = int(parameters[0])
                if shell_index not in excluded:
                    self.drude_parent_by_shell[shell_index] = int(parameters[1])
                    spring_constants[shell_index] = self._drude_spring_constant(parameters)
            if not excluded:
                continue

            # Rebuild the DrudeForce without oscillators whose parent is in the QM
            # region; retaining those would count classical QM-site polarization
            # in addition to the QM electronic response.
            replacement = openmm.DrudeForce()
            replacement.setName(force.getName())
            replacement.setForceGroup(force.getForceGroup())
            replacement.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
            # Screened pairs refer to positions in the DrudeForce, not to particle indices
            kept_drudes = {}
            for drude_index, parameters in enumerate(particles):
                if int(parameters[0]) not in excluded:
                    kept_drudes[drude_index] = replacement.addParticle(*parameters)
            for pair_index in range(force.getNumScreenedPairs()):
                p1, p2, thole = force.getScreenedPairParameters(pair_index)
                if p1 in kept_drudes and p2 in kept_drudes:
                    replacement.addScreenedPair(kept_drudes[p1], kept_drudes[p2], thole)

            system.removeForce(force_index)
            if kept_drudes:
                system.addForce(replacement)

        # Virtual lone-pair sites attached to QM atoms also represent classical
        # polarization and must be removed along with the QM Drude oscillators.
        qm_virtual_sites = []
        for atom_index in range(system.getNumParticles()):
            if not system.isVirtualSite(atom_index):
                continue
            virtual_site = system.getVirtualSite(atom_index)
            parent_indices = [virtual_site.getParticle(i)
                              for i in range(virtual_site.getNumParticles())]
            if qm_atoms.intersection(parent_indices):
                qm_virtual_sites.append(atom_index)
        qm_polarization_sites.extend(qm_virtual_sites)

        qm_polarization_sites = sorted(set(qm_polarization_sites))
        if qm_polarization_sites:
            self.mm_theory.update_charges(qm_polarization_sites,
                                          [0.0] * len(qm_polarization_sites))
            self.mm_theory.delete_exceptions(qm_polarization_sites)
            for atom_index in qm_polarization_sites:
                self.charges[atom_index] = 0.0

        self.drude_particle_indices = sorted(set(active_drudes))
        self.drude_spring_constants = np.array([spring_constants[i] for i in self.drude_particle_indices])
        self.drude_site_indices = sorted(all_drude_sites)
        virtual_site_indices = {index for index in range(system.getNumParticles())
                                if system.isVirtualSite(index)}
        self.mm_point_site_indices = sorted(all_drude_sites.union(virtual_site_indices))
        self.virtual_site_indices = sorted(virtual_site_indices)
        if not self.drude_particle_indices:
            raise ValueError("embedding='drude' found no Drude particles in the MM region")

    @staticmethod
    def _drude_spring_constant(parameters):
        """Stiffest Drude spring constant (Eh/Bohr^2) from DrudeForce particle parameters.

        k = q^2/(4 pi eps0 alpha). Anisotropic Drudes scale k by 1/a12, 1/a34 and
        1/(3-a12-a34) along their axes; the stiffest axis is used so that a
        displacement of -g/k never overshoots along any axis.
        """
        from openmm import unit
        charge = parameters[5].value_in_unit(unit.elementary_charge)
        alpha = parameters[6].value_in_unit(unit.nanometer**3)
        # 138.935456 kJ/mol nm e^-2; 1 Eh = 2625.4996394799 kJ/mol; 1 Bohr = 0.052917721092 nm
        k = 138.935456 * charge**2 / alpha / 2625.4996394799 * 0.052917721092**2
        aniso12, aniso34 = float(parameters[7]), float(parameters[8])
        if aniso12 > 0 and aniso34 > 0:
            k /= min(aniso12, aniso34, 3.0 - aniso12 - aniso34)
        return k

    def _create_virtual_site_context(self):
        """OpenMM context that only knows the virtual sites and an external force on them."""
        import copy
        import openmm
        system = copy.deepcopy(self.mm_theory.system)
        for force_index in reversed(range(system.getNumForces())):
            system.removeForce(force_index)
        force = openmm.CustomExternalForce("gx*x+gy*y+gz*z")
        for parameter in ("gx", "gy", "gz"):
            force.addPerParticleParameter(parameter)
        for index in self.virtual_site_indices:
            force.addParticle(index, [0.0, 0.0, 0.0])
        system.addForce(force)
        self._virtual_site_force = force
        self._virtual_site_context = openmm.Context(system, openmm.VerletIntegrator(0.001),
                                                    openmm.Platform.getPlatformByName("Reference"))

    def _place_virtual_sites(self, coords):
        """Put the virtual sites (lone pairs) where their parent atoms define them. Coordinates in Angstrom."""
        if not self.virtual_site_indices:
            return
        from openmm import unit
        if self._virtual_site_context is None:
            self._create_virtual_site_context()
        self._virtual_site_context.setPositions(coords * 0.1)
        self._virtual_site_context.computeVirtualSites()
        positions = self._virtual_site_context.getState(getPositions=True).getPositions(asNumpy=True)
        coords[self.virtual_site_indices] = positions.value_in_unit(unit.angstrom)[self.virtual_site_indices]

    def _virtual_site_gradient_to_parents(self, coords, gradient):
        """Move the QM point-charge gradient of the virtual sites to their parent atoms.

        OpenMM has already done this for the MM gradient. OpenMM also does the
        chain rule here, so that all types of virtual sites are supported.
        """
        if not self.virtual_site_indices:
            return gradient
        for i, index in enumerate(self.virtual_site_indices):
            self._virtual_site_force.setParticleParameters(i, index, self.QM_PC_gradient[index])
        self._virtual_site_force.updateParametersInContext(self._virtual_site_context)
        self._virtual_site_context.setPositions(coords * 0.1)
        forces = self._virtual_site_context.getState(getForces=True).getForces(asNumpy=True)
        gradient = gradient - np.array(forces._value)
        gradient[self.virtual_site_indices] = 0.0
        return gradient

    def drude_scf_run(self, current_coords=None, elems=None, Grad=False, numcores=1,
                      label=None, charge=None, mult=None):
        """Relax MM Drude coordinates to self-consistency with the QM/MM energy.

        Each Drude is moved by -g/k (g: QM/MM gradient on the Drude, k: its spring
        constant), the usual self-consistent field iteration for Drude oscillators.
        Only gradients are used: OpenMM's CPU, CUDA and OpenCL platforms compute
        energies in single or mixed precision, and the energy changes close to
        convergence are smaller than that noise, which makes an energy-based line
        search stall.
        """
        if current_coords is None:
            current_coords = self.fragment.coords
        current_coords = np.array(current_coords, dtype=float, copy=True)
        self._place_virtual_sites(current_coords)
        drude_indices = np.asarray(self.drude_particle_indices, dtype=int)
        bohr_per_angstrom = 1.8897261254578281

        if (self._drude_scf_coords is None
                or not np.array_equal(current_coords[drude_indices],
                                      self.fragment.coords[drude_indices])):
            drude_coords = current_coords[drude_indices] * bohr_per_angstrom
        else:
            drude_coords = self._drude_scf_coords.copy()
        step_scale = 1.0 / self.drude_spring_constants[:, None]

        for iteration in range(self.drude_scf_maxiter + 1):
            trial_coords = current_coords.copy()
            trial_coords[drude_indices] = drude_coords / bohr_per_angstrom
            energy, gradient = self.elstat_run(
                current_coords=trial_coords, elems=elems, Grad=True, numcores=numcores,
                label=label, charge=charge, mult=mult)
            drude_gradient = gradient[drude_indices]
            residual = np.max(np.abs(drude_gradient))
            if self.printlevel >= 2:
                print(f"Drude SCF iteration {iteration}: energy {energy:.10f} Eh, "
                      f"max |gradient| {residual:.3e} Eh/Bohr")
            if residual <= self.drude_scf_tolerance:
                break
            if iteration == self.drude_scf_maxiter:
                raise RuntimeError(
                    "Drude self-consistent optimization did not converge: "
                    f"max |gradient|={residual:.3e} Eh/Bohr after {iteration} iterations")
            drude_coords = drude_coords - drude_gradient * step_scale

        self._drude_scf_coords = drude_coords.copy()
        self.drude_scf_iterations = iteration
        self.drude_scf_residual = residual
        final_gradient = self._virtual_site_gradient_to_parents(trial_coords, gradient)
        # These are minimized internal coordinates; report their stationary
        # gradient as zero to callers optimizing only the nuclear coordinates.
        final_gradient[drude_indices] = 0.0
        # Keep the optimized Drude coordinates available to the caller without
        # mutating nuclear coordinates supplied explicitly to run().
        self.fragment.coords[drude_indices] = self._drude_scf_coords / bohr_per_angstrom
        self.fragment.coords[self.virtual_site_indices] = current_coords[self.virtual_site_indices]
        if Grad:
            return energy, final_gradient
        return energy

    # Mechanical embedding run
    def mech_run(self, current_coords=None, elems=None, Grad=False, numcores=1, exit_after_customexternalforce_update=False, label=None, charge=None, mult=None):
        module_init_time=time.time()
        CheckpointTime = time.time()
        if self.printlevel >= 2:
            print("Embedding: Mechanical")

        #############################################
        # If this is first run then do QM/MM runprep
        # Only do once to avoid cost in each step
        #############################################
        if self.runcalls == 0:
            print("First QMMMTheory run. Running runprep")
            self.runprep(current_coords)
            # This creates self.current_qmelems,
            # self.linkatoms_dict, self.linkatom_indices, self.num_linkatoms, self.linkatoms_coords

        # Updating runcalls
        self.runcalls+=1

        #########################################################################################
        # General QM-code energy+gradient call.
        #########################################################################################

        # Split current_coords into MM-part and QM-part efficiently.
        used_mmcoords, used_qmcoords = current_coords[~self.xatom_mask], current_coords[self.xatom_mask]

        if self.linkatoms is True:
            # Update linkatom coordinates. Sets: self.linkatoms_dict, self.linkatom_indices, self.num_linkatoms, self.linkatoms_coords
            linkatoms_coords = self.create_linkatoms(current_coords)
            # Add linkatom coordinates to QM-coordinates
            used_qmcoords = np.append(used_qmcoords, np.array(linkatoms_coords), axis=0)

        # If numcores was set when calling QMMMTheory.run then using, otherwise use self.numcores
        if numcores == 1:
            numcores = self.numcores

        if self.printlevel >= 2:
            print("Running QM/MM object with {} cores available".format(numcores))

        ################
        # QMTheory.run
        ################
        print_time_rel(module_init_time, modulename='before-QMstep', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
        CheckpointTime = time.time()
        if self.qm_theory_name == "None" or self.qm_theory_name == "ZeroTheory":
            print("No QMtheory. Skipping QM calc")
            QMenergy=0.0;self.linkatoms=False
            # QMgradient=np.array([0.0, 0.0, 0.0])
            QMgradient=np.zeros((len(used_qmcoords),3))
        else:
            # Calling QM theory, providing current QM and MM coordinates.
            if Grad is True:
                QMenergy, QMgradient = self.qm_theory.run(current_coords=used_qmcoords, qm_elems=self.current_qmelems, Grad=True, 
                                                          PC=False, numcores=numcores, charge=charge, mult=mult)
            else:
                QMenergy = self.qm_theory.run(current_coords=used_qmcoords, qm_elems=self.current_qmelems, Grad=False, 
                                              PC=False, numcores=numcores, charge=charge, mult=mult)

        print_time_rel(CheckpointTime, modulename='QM step', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
        CheckpointTime = time.time()

        ############################
        # Update QM-region charges
        ############################

        if self.update_QMregion_charges:
            print("update_QMregion_charges is True")
            print("Will try to find charges attribute in QM-object")
            try:
                newqmcharges = self.qm_theory.charges
            except:
                print("error: found no charges attribute of QMTheory object. update_QMregion_charges can not be used")
                ashexit()
            # Removing linkatoms
            if self.num_linkatoms > 0:
                newqmcharges = newqmcharges[0:-self.num_linkatoms]
            for i, index in enumerate(self.qmatoms):
                self.charges[index] = newqmcharges[i]
            print("Updating charges of QM-region in MMTheory object")
            self.mm_theory.update_charges(self.qmatoms,[i for i in newqmcharges])
        print("Defined charges of QM-region:")
        for i in self.qmatoms:
            print(f"QM atom {i} has charge : {self.charges[i]}")

        ##################################################################################
        # QM/MM gradient: Initializing and then adding QM gradient, linkatom gradient
        ##################################################################################

        self.QMenergy = QMenergy

        # Initializing QM/MM gradient
        self.QM_MM_gradient = np.zeros((len(current_coords), 3))
        if Grad:
            Grad_prep_CheckpointTime = time.time()
            # Defining QMgradient without linkatoms if present
            if self.linkatoms is True:
                self.QMgradient = QMgradient
                self.QMgradient_wo_linkatoms=QMgradient[0:-self.num_linkatoms] #remove linkatoms
            else:
                self.QMgradient = QMgradient
                self.QMgradient_wo_linkatoms=QMgradient

            # Adding QM gradient (without linkatoms) to QM_MM_gradient
            self.QM_MM_gradient[self.qmatoms] += self.QMgradient_wo_linkatoms

            # LINKATOM FORCE PROJECTION
            # Add contribution to QM1 and MM1 contribution???
            if self.linkatoms is True:
                CheckpointTime = time.time()

                for pair in sorted(self.linkatoms_dict.keys()):
                    # Grabbing linkatom data
                    linkatomindex = self.linkatom_indices.pop(0)
                    Lgrad = self.QMgradient[linkatomindex]
                    Lcoord = self.linkatoms_dict[pair]
                    # Grabbing QMatom info
                    fullatomindex_qm = pair[0]
                    qmatomindex = fullindex_to_qmindex(fullatomindex_qm, self.qmatoms)
                    Qcoord = used_qmcoords[qmatomindex]
                    # Grabbing MMatom info
                    fullatomindex_mm = pair[1]
                    Mcoord = current_coords[fullatomindex_mm]
                    # Getting gradient contribution to QM1 and MM1 atoms from linkatom
                    if self.linkatom_forceproj_method == "adv":
                        QM1grad_contrib, MM1grad_contrib = linkatom_force_adv(Qcoord, Mcoord, Lcoord, Lgrad)
                    elif self.linkatom_forceproj_method == "lever": 
                        QM1grad_contrib, MM1grad_contrib = linkatom_force_lever(Qcoord, Mcoord, Lcoord, Lgrad)
                    else:
                        print("Unknown linkatom_forceproj_method. Exiting")
                        ashexit()
                    if self.printlevel > 2:
                        print(f"Linkatom {pair}: QM1 contrib {QM1grad_contrib}, MM1 contrib {MM1grad_contrib}")
                    # Updating full QM_MM_gradient
                    self.QM_MM_gradient[fullatomindex_qm] += QM1grad_contrib
                    self.QM_MM_gradient[fullatomindex_mm] += MM1grad_contrib

            # Defining QM_PC_gradient for simplicity (used by OpenMM_MD)
            self.QM_PC_gradient = self.QM_MM_gradient


            print_time_rel(CheckpointTime, modulename='linkatomgrad prepare', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            print_time_rel(Grad_prep_CheckpointTime, modulename='QM/MM gradient prepare', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            CheckpointTime = time.time()
        else:
            # No Grad
            self.QMenergy = QMenergy

        ################
        # MM THEORY
        ################
        if self.mm_theory_name == "NonBondedTheory":
            if self.printlevel >= 2:
                print("Running MM theory as part of QM/MM.")
                print("Using MM on full system.")
                print("Passing QM atoms to MMtheory run so that QM-QM pairs are skipped in LJ pairlist")
            self.MMenergy, self.MMgradient = self.mm_theory.run(current_coords=current_coords,
                                                               charges=self.charges, connectivity=self.connectivity,
                                                               qmatoms=self.qmatoms, actatoms=self.actatoms)
            # NOTE: Special: For mechanical embedding the charges have not been set to zero
            # Means we get QM-QM charge interactions (double-counting) that we need to correct
            # TODO: Should move this logic into module_MM instead. However, we have to implement for numpy, julia etc.
            # Calculating QM-QM contribution 
            qm_charges = [self.charges[i] for i in self.qmatoms]
            qm_coords = current_coords[self.qmatoms]
            E_qm_qm_elstat, G_qm_qm_elstat  = coulombcharge(qm_charges, qm_coords, mode="numpy")
            # Correcting E and G
            self.MMenergy -= E_qm_qm_elstat
            self.MMgradient[self.qmatoms] -= G_qm_qm_elstat

        elif self.mm_theory_name == "OpenMMTheory":
            if self.printlevel >= 2:
                print("Using OpenMM theory as part of QM/MM.")
            if Grad:
                CheckpointTime = time.time()
                # print("QM/MM Grad is True")
                # Provide self.QM_MM_gradient to OpenMMTheory
                if self.openmm_externalforce is True:
                    print_if_level("OpenMM externalforce is True", self.printlevel,2)
                    # Calculate energy associated with external force so that we can subtract it later
                    # self.extforce_energy = 3 * np.mean(np.sum(self.QM_MM_gradient * current_coords * 1.88972612546, axis=0))
                    scaled_current_coords = current_coords * 1.88972612546
                    self.extforce_energy = 3 * np.mean(np.sum(self.QM_MM_gradient * scaled_current_coords, axis=0))
                    print_if_level(f"Extforce energy: {self.extforce_energy}", self.printlevel,2)
                    print_time_rel(CheckpointTime, modulename='extforce prepare', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
                    # NOTE: Now moved mm_theory.update_custom_external_force call to MD simulation instead
                    # as we don't have access to simulation object here anymore. Uses self.QM_PC_gradient
                    if exit_after_customexternalforce_update is True:
                        print_if_level("OpenMM custom external force updated. Exit requested", self.printlevel,2)
                        # This is used if OpenMM MD is handling forces and dynamics
                        return  self.QMenergy,self.QM_MM_gradient

                self.MMenergy, self.MMgradient = self.mm_theory.run(current_coords=current_coords, qmatoms=self.qmatoms, Grad=True)
            else:
                if self.printlevel >= 2:
                    print("QM/MM Grad is false")
                self.MMenergy = self.mm_theory.run(current_coords=current_coords, qmatoms=self.qmatoms)
        else:
            self.MMenergy=0
        print_time_rel(CheckpointTime, modulename='MM step', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
        CheckpointTime = time.time()

        if Grad:
            # Now assemble full QM/MM gradient by adding MM gradient
            assert len(self.QM_MM_gradient) == len(self.MMgradient)
            self.QM_MM_gradient = self.QM_MM_gradient + self.MMgradient

        # Final QM/MM Energy
        self.QM_MM_energy = self.QMenergy+self.MMenergy-self.subtractive_correction_E

        # Final QM/MM Gradient
        # Possible subtractive correction
        self.QM_MM_gradient -= self.subtractive_correction_G

        if self.printlevel >= 2:
            blankline()
            print("{:<20} {:>20.12f}".format("QM energy: ", self.QMenergy))
            print("{:<20} {:>20.12f}".format("MM energy: ", self.MMenergy))
            print("{:<20} {:>20.12f}".format("Subtractive correction energy: ", self.subtractive_correction_E))
            print("{:<20} {:>20.12f}".format("QM/MM energy: ", self.QM_MM_energy))
            blankline()

        # FINAL QM/MM GRADIENT ASSEMBLY and return
        if Grad is True:
            if self.printlevel >=3:
                print("Printlevel >=3: Printing all gradients to disk")
                # Writing QM gradient only
                ash.modules.module_coords.write_coords_all(self.QMgradient_wo_linkatoms, self.qmelems, indices=self.qmatoms, file="QMgradient-without-linkatoms_{}".format(label), description="QM gradient w/o linkatoms {} (au/Bohr):".format(label))
                # Writing QM+Linkatoms gradient
                ash.modules.module_coords.write_coords_all(self.MMgradient, self.elems, indices=self.allatoms, file="MMgradient_{}".format(label), description="MM gradient {} (au/Bohr):".format(label))
                # Writing full QM/MM gradient
                ash.modules.module_coords.write_coords_all(self.QM_MM_gradient, self.elems, indices=self.allatoms, file="QM_MMgradient_{}".format(label), description="QM/MM gradient {} (au/Bohr):".format(label))
            if self.printlevel >= 2:
                print(BC.WARNING,BC.BOLD,"------------ENDING QM/MM MODULE-------------",BC.END)
            print_time_rel(module_init_time, modulename='QM/MM mech run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            return self.QM_MM_energy, self.QM_MM_gradient
        else:
            print_time_rel(module_init_time, modulename='QM/MM mech run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            return self.QM_MM_energy

    def create_linkatoms(self, current_coords):
        checkpoint=time.time()
        # Get linkatom coordinates
        self.linkatoms_dict = ash.modules.module_coords.get_linkatom_positions(self.boundaryatoms,self.qmatoms, current_coords, self.elems,
                                                                               linkatom_method=self.linkatom_method, linkatom_type=self.linkatom_type,
                                                                               linkatom_simple_distance=self.linkatom_simple_distance,
                                                                               linkatom_ratio=self.linkatom_ratio)
        printdebug("linkatoms_dict:", self.linkatoms_dict)
        if self.printlevel > 1:
            print("Adding linkatom positions to QM coords")
        self.linkatom_indices = [len(self.qmatoms)+i for i in range(0,len(self.linkatoms_dict))]
        self.num_linkatoms = len(self.linkatom_indices)
        linkatoms_coords = [self.linkatoms_dict[pair] for pair in sorted(self.linkatoms_dict.keys())]

        print_time_rel(checkpoint, modulename='create_linkatoms', moduleindex=3, currprintlevel=self.printlevel, currthreshold=2)
        return linkatoms_coords

    # Run-preparation (for both electrostatic and mechanical)
    # Things that only have to be done in the first QM/MM run
    def runprep(self, current_coords):
        print("Inside QMMMTheory runprep")
        init_time_runprep=time.time()
        CheckpointTime=time.time()

        # Set basic element lists
        self.qmelems = [self.elems[i] for i in self.qmatoms]
        self.mmelems = [self.elems[i] for i in self.mmatoms]
        self.mm_elems_for_qmprogram = self.mmelems
        if self.embedding.lower() == "polembed_drude":
            # Some QM point-charge interfaces (e.g. CP2K GEEP) require an
            # element label for every charge; Drude sites are charge-only sites.
            drude_sites = set(self.mm_point_site_indices)
            self.mm_elems_for_qmprogram = [
                "H" if atom_index in drude_sites else self.elems[atom_index]
                for atom_index in self.mmatoms]

        # LINKATOMS (both mech and elstat)
        check_before_linkatoms=time.time()
        if self.linkatoms is True:
            linkatoms_coords = self.create_linkatoms(current_coords)
            self.current_qmelems = self.qmelems + [self.linkatom_type]*self.num_linkatoms
            if self.printlevel > 1:
                print("Number of MM atoms:", len(self.mmatoms))
                print(f"There are {self.num_linkatoms} linkatoms")
            # Do possible Charge-shifting. MM1 charge distributed to MM2 atoms
            if self.embedding.lower() in ("elstat", "emle-elstat", "polembed_drude"):
                # Overwritten later, only matters for CP2K GEEP
                if self.printlevel > 1:
                    print("Doing charge-shifting...")

                # CHARGEBOUNDARY METHOD
                if self.chargeboundary_method == "shift":
                    print("Chargeboundary method is:  shift  ")
                    self.ShiftMMCharges() # Creates self.pointcharges
                    # Defining pointcharges as only containing MM atoms
                    self.pointcharges = [self.pointcharges[i] for i in self.mmatoms]

                    if self.dipole_correction is True:
                        print("Dipole correction is on. Adding dipole charges")
                        self.SetDipoleCharges(current_coords) # Creates self.dipole_charges and self.dipole_coords

                        # Adding dipole charge coords to MM coords (given to QM code) and defining pointchargecoords
                        if self.printlevel > 1:
                            print("Adding {} dipole charges to PC environment".format(len(self.dipole_charges)))

                        # Adding dipole charges to MM charges list (given to QM code)
                        self.pointcharges = list(self.pointcharges)+list(self.dipole_charges)
                        # Using element H for dipole charges. Only matters for CP2K GEEP
                        self.mm_elems_for_qmprogram += ['H']*len(self.dipole_charges)
                        if self.printlevel > 1: print("Number of pointcharges after dipole addition: ", len(self.pointcharges))
                        print_time_rel(check_before_linkatoms, modulename='Linkatom-dipolecorrection', moduleindex=3, currprintlevel=self.printlevel, currthreshold=2)
                    else:
                        print("Dipole correction is off. Not adding any dipole charges")
                        if self.printlevel > 1: print("Number of pointcharges: ", len(self.pointcharges))
                # RCD
                elif self.chargeboundary_method == "rcd":
                    print("Chargeboundary method is:  rcd  ")
                    self.pointcharges, RCD_additional_charges = self.RCD_shifting_prep(self.charges_qmregionzeroed)
                    self.mm_elems_for_qmprogram += ['H']*len(RCD_additional_charges)
                else:
                    print(f"Unknown chargeboundary_method: {self.chargeboundary_method} . Exiting")
                    ashexit()

                if self.printlevel > 1: 
                    print("Number of pointcharges defined for whole system: ", len(self.pointcharges))
                if self.printlevel > 1:
                    print("Number of pointcharges defined for MM region: ", len(self.pointcharges))

        # CASE: No Linkatoms
        else:
            # The base point-charge element list was set above.
            self.num_linkatoms = 0
            # If no linkatoms then use original self.qmelems
            self.current_qmelems = self.qmelems
            # If no linkatoms then self.pointcharges are just original charges with QM-region zeroed
            if self.embedding.lower() == "elstat" or self.embedding.lower() == "polembed_drude"  or self.embedding.lower() == "emle-elstat":
                self.pointcharges = [self.charges_qmregionzeroed[i] for i in self.mmatoms]

        # NOTE: Now we have updated MM-coordinates (if doing linkatoms, with dipolecharges etc) and updated mm-charges (more, due to dipolecharges if linkatoms)
        # We also have MMcharges that have been set to zero due to QM/MM
        # We do not delete charges but set to zero
        # If no qmatoms then do MM-only
        if len(self.qmatoms) == 0:
            print("No qmatoms list provided. Setting QMtheory to None")
            self.qm_theory_name="None"
            self.QMenergy=0.0

        # For truncatedPC option.
        self.pointcharges_original=copy.copy(self.pointcharges)

        # Initialize QM_PC_gradient for efficiency
        if self.embedding.lower() == "elstat" or self.embedding.lower() == "polembed_drude" or self.embedding.lower() == "emle-elstat":
            self.QM_PC_gradient = np.zeros((len(self.allatoms), 3))

        print_time_rel(init_time_runprep, modulename='runprep', moduleindex=3, currprintlevel=self.printlevel, currthreshold=2)

    # Electrostatic embedding run
    def elstat_run(self, current_coords=None, elems=None, Grad=False, numcores=1, 
                   exit_after_customexternalforce_update=False, label=None, charge=None, mult=None, use_emle=False):
        module_init_time=time.time()
        CheckpointTime = time.time()

        if self.printlevel >= 2:
            print("Embedding: Electrostatic")
            if use_emle:
                print("Using EMLE")

        #############################################
        # If this is first run then do QM/MM runprep
        # Only do once to avoid cost in each step
        #############################################
        if self.runcalls == 0:
            print("First QMMMTheory run. Running runprep")
            self.runprep(current_coords)
            # This creates self.pointcharges, self.current_qmelems, self.mm_elems_for_qmprogram
            # self.linkatoms_dict, self.linkatom_indices, self.num_linkatoms, self.linkatoms_coords

        # Updating runcalls
        self.runcalls+=1

        #########################################################################################
        # General QM-code energy+gradient call.
        #########################################################################################

        # Split current_coords into MM-part and QM-part efficiently.
        used_mmcoords, used_qmcoords = current_coords[~self.xatom_mask], current_coords[self.xatom_mask]

        if self.linkatoms is True:
            # Update linkatom coordinates. Sets: self.linkatoms_dict, self.linkatom_indices, self.num_linkatoms, self.linkatoms_coords
            linkatoms_coords = self.create_linkatoms(current_coords)
            # Add linkatom coordinates to QM-coordinates
            used_qmcoords = np.append(used_qmcoords, np.array(linkatoms_coords), axis=0)

        # Update self.pointchargecoords based on new current_coords
        # print("self.dipole_correction:", self.dipole_correction)
        if self.chargeboundary_method == "shift" and self.dipole_correction is True:
            self.SetDipoleCharges(current_coords) # Note: running again
            self.pointchargecoords = np.append(used_mmcoords, np.array(self.dipole_coords), axis=0)
        elif self.chargeboundary_method == "rcd":
            #Appends RCD chargepositions to MM-coords
            self.pointchargecoords = self.RCD_shifting_update(used_mmcoords, current_coords)
        else:
            self.pointchargecoords = used_mmcoords

        # TRUNCATED PC Option: Speeding up QM/MM jobs of large systems by passing only a truncated PC field to the QM-code most of the time
        # Speeds up QM-pointcharge gradient that otherwise dominates
        # TODO: TruncatedPC is inactive
        if self.TruncatedPC is True:
            self.TruncatedPCfunction(used_qmcoords)

            # Modifies self.pointcharges and self.pointchargecoords
            # print("Number of charges after truncation :", len(self.pointcharges))
            # print("Number of charge coordinates after truncation :", len(self.pointchargecoords))

        # If numcores was set when calling QMMMTheory.run then using, otherwise use self.numcores
        if numcores == 1:
            numcores = self.numcores

        if self.printlevel > 1:
            print("Number of pointcharges (to QM program):", len(self.pointcharges))
            print("Number of charge coordinates:", len(self.pointchargecoords))
        if self.printlevel >= 2:
            print("Running QM/MM object with {} cores available".format(numcores))

        qm_pc_coords = self.pointchargecoords
        qm_pc_charges = self.pointcharges
        qm_pc_elems = self.mm_elems_for_qmprogram
        active_pc_indices = None
        qm_pc_enabled = self.PC
        if self.embedding.lower() == "polembed_drude" and self.PC and not use_emle:
            # Drude PSFs include charge-only sites and QM atoms whose MM charges
            # have been zeroed. Omitting zero charges avoids singular xTB PC
            # gradients at coincident sites; restore the full gradient shape below.
            active_pc_indices = np.flatnonzero(np.asarray(self.pointcharges, dtype=float) != 0.0)
            qm_pc_coords = np.asarray(self.pointchargecoords)[active_pc_indices]
            qm_pc_charges = np.asarray(self.pointcharges)[active_pc_indices]
            qm_pc_elems = [self.mm_elems_for_qmprogram[i] for i in active_pc_indices]
            qm_pc_enabled = len(active_pc_indices) > 0
        ################
        # QMTheory.run
        ################
        print_time_rel(module_init_time, modulename='before-QMstep', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
        CheckpointTime = time.time()
        if self.qm_theory_name == "None" or self.qm_theory_name == "ZeroTheory":
            print("No QMtheory. Skipping QM calc")
            QMenergy=0.0;self.linkatoms=False;PCgradient=np.array([0.0, 0.0, 0.0])
            QMgradient=np.array([0.0, 0.0, 0.0])
        else:

            #TODO: Add check whether QM-code supports both pointcharges and pointcharge-gradient?

            #Calling QM theory, providing current QM and MM coordinates.
            if Grad is True:
                if qm_pc_enabled is True:

                    if use_emle:
                        print("EMLE elstat embedding")
                        # EMLE-elstat
                        # 1. Regular vacuum QM
                        E_QMvac, E_QMvacgradient = self.qm_theory.run(current_coords=used_qmcoords,
                                                        current_MM_coords=self.pointchargecoords, MMcharges=self.pointcharges,
                                                        qm_elems=self.current_qmelems, Grad=True, PC=False, numcores=numcores, charge=charge, mult=mult)
                        print("E_QM (vacuum):", E_QMvac)
                        print("E_QMvacgradient:", E_QMvacgradient)
                        # 2. EMLE -elstat
                        from ash.interfaces.interface_emle import EMLE_run
                        E_EMLE, G_EMLE_QMpart, PCgradient = EMLE_run(elemstonuccharges(self.current_qmelems), self.pointcharges, used_qmcoords, self.pointchargecoords, None, charge, 
                                                                          platform="cpu", model=None, method="electrostatic", Grad=True)
                        print("E_EMLE QM-MM elstat):", E_EMLE)
                        print("G_EMLE_QMpart:", G_EMLE_QMpart)

                        # Polarized QM-energy
                        QMenergy = E_QMvac + E_EMLE
                        print("Polarized QM-energy:", QMenergy)
                        # QM-region gradient
                        QMgradient = E_QMvacgradient + G_EMLE_QMpart
                        print("QMgradient:", QMgradient)
                        print("PCgradient:", PCgradient)
                    else:
                        # Regular elstat
                        QMenergy, QMgradient, PCgradient = self.qm_theory.run(current_coords=used_qmcoords,
                                                                                         current_MM_coords=qm_pc_coords,
                                                                                         MMcharges=qm_pc_charges,
                                                                                         qm_elems=self.current_qmelems, mm_elems=qm_pc_elems,
                                                                                         charge=charge, mult=mult,
                                                                                         Grad=True, PC=qm_pc_enabled, numcores=numcores)
                    if active_pc_indices is not None:
                        full_pcgradient = np.zeros((len(self.pointcharges), 3))
                        full_pcgradient[active_pc_indices] = PCgradient
                        PCgradient = full_pcgradient
                else:
                    QMenergy, QMgradient = self.qm_theory.run(current_coords=used_qmcoords,
                                                      current_MM_coords=qm_pc_coords, MMcharges=qm_pc_charges,
                                                      qm_elems=self.current_qmelems, Grad=True, PC=False, numcores=numcores, charge=charge, mult=mult)
                    PCgradient = np.zeros((len(self.pointcharges), 3))
            else:
                if use_emle:
                    print("EMLE elstat embedding (Grad=False)")
                    # EMLE-elstat
                    # 1. Regular vacuum QM
                    E_QMvac = self.qm_theory.run(current_coords=used_qmcoords,
                                                    current_MM_coords=self.pointchargecoords, MMcharges=self.pointcharges,
                                                    qm_elems=self.current_qmelems, Grad=False, PC=False, numcores=numcores, charge=charge, mult=mult)
                    print("E_QM (vacuum):", E_QMvac)
                    # 2. EMLE -elstat
                    from ash.interfaces.interface_emle import EMLE_run
                    E_EMLE= EMLE_run(elemstonuccharges(self.current_qmelems), self.pointcharges, used_qmcoords, self.pointchargecoords, None, charge, 
                                                                        platform="cpu", model=None, method="electrostatic", Grad=False)
                    print("E_EMLE QM-MM elstat):", E_EMLE)
                    # Polarized QM-energy
                    QMenergy = E_QMvac + E_EMLE
                    print("Polarized QM-energy:", QMenergy)
                else:
                    QMenergy = self.qm_theory.run(current_coords=used_qmcoords,
                                                        current_MM_coords=qm_pc_coords, MMcharges=qm_pc_charges, mm_elems=qm_pc_elems,
                                                        qm_elems=self.current_qmelems, Grad=False, PC=qm_pc_enabled, numcores=numcores, charge=charge, mult=mult)

        print_time_rel(CheckpointTime, modulename='QM step', moduleindex=2,currprintlevel=self.printlevel, currthreshold=1)
        CheckpointTime = time.time()

        # Final QM/MM gradient. Combine QM gradient, MM gradient, PC-gradient (elstat MM gradient from QM code).
        # Do linkatom force projections in the end
        # UPDATE: Do MM step in the end now so that we have options for OpenMM extern force
        if Grad is True:
            Grad_prep_CheckpointTime = time.time()
            # assert len(self.allatoms) == len(self.MMgradient)
            # Defining QMgradient without linkatoms if present
            if self.linkatoms==True:
                self.QMgradient = QMgradient
                QMgradient_wo_linkatoms=QMgradient[0:-self.num_linkatoms] #remove linkatoms
            else:
                self.QMgradient = QMgradient
                QMgradient_wo_linkatoms=QMgradient

            # if self.printlevel >= 2:
            #    ash.modules.module_coords.write_coords_all(self.QMgradient_wo_linkatoms, self.qmelems, indices=self.allatoms, file="QMgradient_wo_linkatoms", description="QM+ gradient withoutlinkatoms (au/Bohr):")


            # TRUNCATED PC Option:
            if self.TruncatedPC is True:
                # DONE ONCE: CALCULATE FULL PC GRADIENT TO DETERMINE CORRECTION
                if self.TruncatedPC_recalc_flag is True:
                    CheckpointTime = time.time()
                    truncfullCheckpointTime = time.time()

                    # We have calculated truncated QM and PC gradient
                    QMgradient_trunc = QMgradient
                    PCgradient_trunc = PCgradient

                    print("Now calculating full QM and PC gradient")
                    print("Number of PCs provided to QM-program:", len(self.pointcharges_full))
                    QMenergy_full, QMgradient_full, PCgradient_full = self.qm_theory.run(current_coords=used_qmcoords,
                                                                                         current_MM_coords=self.pointchargecoords_full,
                                                                                         MMcharges=self.pointcharges_full,
                                                                                         qm_elems=self.current_qmelems, charge=charge, mult=mult,
                                                                                         Grad=True, PC=True, numcores=numcores)
                    print_time_rel(CheckpointTime, modulename='trunc-pc full calculation', moduleindex=3)
                    CheckpointTime = time.time()

                    #TruncPC correction to QM energy
                    self.truncPC_E_correction = QMenergy_full - QMenergy
                    print(f"Truncated PC energy correction: {self.truncPC_E_correction} Eh")
                    self.QMenergy = QMenergy + self.truncPC_E_correction
                    #Now determine the correction once and for all
                    CheckpointTime = time.time()
                    self.calculate_truncPC_gradient_correction(QMgradient_full, PCgradient_full, QMgradient_trunc, PCgradient_trunc)
                    print_time_rel(CheckpointTime, modulename='calculate_truncPC_gradient_correction', moduleindex=3)
                    CheckpointTime = time.time()

                    #Now defining final QMgradient and PCgradient
                    self.QMgradient_wo_linkatoms, self.PCgradient =  self.TruncatedPCgradientupdate(QMgradient_wo_linkatoms,PCgradient)
                    print_time_rel(CheckpointTime, modulename='truncPC_gradient update ', moduleindex=3)
                    print_time_rel(truncfullCheckpointTime, modulename='trunc-full-step pcgrad update', moduleindex=3)

                else:
                    CheckpointTime = time.time()
                    #TruncPC correction to QM energy
                    self.QMenergy = QMenergy + self.truncPC_E_correction
                    self.QMgradient_wo_linkatoms, self.PCgradient =  self.TruncatedPCgradientupdate(QMgradient_wo_linkatoms,PCgradient)
                    print_time_rel(CheckpointTime, modulename='trunc pcgrad update', moduleindex=3)
            else:
                self.QMenergy = QMenergy
                #No TruncPC approximation active. No change to original QM and PCgradient from QMcode
                self.QMgradient_wo_linkatoms = QMgradient_wo_linkatoms
                if self.embedding.lower() == "elstat" or self.embedding.lower() == "polembed_drude" or self.embedding.lower() == "emle-elstat":
                    self.PCgradient = PCgradient

            # Populatee QM_PC gradient (has full system size)
            CheckpointTime = time.time()
            self.make_QM_PC_gradient() #populates self.QM_PC_gradient
            print_time_rel(CheckpointTime, modulename='QMpcgrad prepare', moduleindex=3, currprintlevel=self.printlevel, currthreshold=2)
            #ash.modules.module_coords.write_coords_all(self.QM_PC_gradient, self.elems, indices=self.allatoms, file="QM+PCgradient_{}_init".format(label), description="QM+PC gradient {} (au/Bohr):".format(label))
            #LINKATOM FORCE PROJECTION
            if self.linkatoms is True:
                CheckpointTime = time.time()
                #print("self.linkatoms_dict:", self.linkatoms_dict)
                for pair in sorted(self.linkatoms_dict.keys()):
                    #Grabbing linkatom data
                    linkatomindex=self.linkatom_indices.pop(0)
                    Lgrad=self.QMgradient[linkatomindex]
                    Lcoord=self.linkatoms_dict[pair]
                    #Grabbing QMatom info
                    fullatomindex_qm=pair[0]
                    qmatomindex=fullindex_to_qmindex(fullatomindex_qm,self.qmatoms)
                    Qcoord=used_qmcoords[qmatomindex]
                    #Grabbing MMatom info
                    fullatomindex_mm=pair[1]
                    Mcoord=current_coords[fullatomindex_mm]

                    # Getting gradient contribution to QM1 and MM1 atoms from linkatom
                    if self.linkatom_forceproj_method == "adv":
                        QM1grad_contrib, MM1grad_contrib = linkatom_force_adv(Qcoord, Mcoord, Lcoord, Lgrad)
                    elif self.linkatom_forceproj_method == "lever": 
                        QM1grad_contrib, MM1grad_contrib = linkatom_force_lever(Qcoord, Mcoord, Lcoord, Lgrad)
                    else:
                        print("Unknown linkatom_forceproj_method. Exiting")
                        ashexit()
                    #print("QM1grad contrib:", QM1grad_contrib)
                    #print("MM1grad contrib:", MM1grad_contrib)

                    self.QM_PC_gradient[fullatomindex_qm] += QM1grad_contrib
                    self.QM_PC_gradient[fullatomindex_mm] += MM1grad_contrib

            #ash.modules.module_coords.write_coords_all(self.QM_PC_gradient, self.elems, indices=self.allatoms, file="QM+PCgradient_{}_afterlink".format(label), description="QM+PC gradient {} (au/Bohr):".format(label))
            print_time_rel(CheckpointTime, modulename='linkatomgrad prepare', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            print_time_rel(Grad_prep_CheckpointTime, modulename='QM/MM gradient prepare', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            CheckpointTime = time.time()
        else:
            #No Grad
            self.QMenergy = QMenergy

        # MM THEORY
        if self.mm_theory_name == "NonBondedTheory":
            if self.printlevel >= 2:
                print("Running MM theory as part of QM/MM.")
                print("Using MM on full system. Charges for QM region  have to be set to zero ")
                #printdebug("Charges for full system is: ", self.charges)
                print("Passing QM atoms to MMtheory run so that QM-QM pairs are skipped in pairlist")
                print("Passing active atoms to MMtheory run so that frozen pairs are skipped in pairlist")
            assert len(current_coords) == len(self.charges_qmregionzeroed)

            # NOTE: charges_qmregionzeroed for full system but with QM-charges zeroed (no other modifications)
            #NOTE: Using original system coords here (not with linkatoms, dipole etc.). Also not with deleted zero-charge coordinates.
            #charges list for full system, can be zeroed but we still want the LJ interaction

            self.MMenergy, self.MMgradient= self.mm_theory.run(current_coords=current_coords,
                                                               charges=self.charges_qmregionzeroed, connectivity=self.connectivity,
                                                               qmatoms=self.qmatoms, actatoms=self.actatoms, Grad=Grad)

        elif self.mm_theory_name == "OpenMMTheory":
            if self.printlevel >= 2:
                print("Using OpenMM theory as part of QM/MM.")
            if self.QMChargesZeroed==True:
                if self.printlevel >= 2:
                    print("Using MM on full system. Charges for QM region {} have been set to zero ".format(self.qmatoms))
            else:
                print("QMCharges have not been zeroed")
                ashexit()
            #printdebug("Charges for full system is: ", self.charges)
            #Todo: Need to make sure OpenMM skips QM-QM Lj interaction => Exclude
            #Todo: Need to have OpenMM skip frozen region interaction for speed  => => Exclude
            if Grad is True:
                CheckpointTime = time.time()
                #print("QM/MM Grad is True")
                #Provide QM_PC_gradient to OpenMMTheory

                if self.openmm_externalforce is True:
                    print_if_level("OpenMM externalforce is True", self.printlevel,2)
                    #Calculate energy associated with external force so that we can subtract it later
                    #self.extforce_energy = 3 * np.mean(np.sum(self.QM_PC_gradient * current_coords * 1.88972612546, axis=0))
                    scaled_current_coords = current_coords * 1.88972612546
                    self.extforce_energy = 3 * np.mean(np.sum(self.QM_PC_gradient * scaled_current_coords, axis=0))
                    print_if_level(f"Extforce energy: {self.extforce_energy}", self.printlevel,2)
                    print_time_rel(CheckpointTime, modulename='extforce prepare', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
                    #NOTE: Now moved mm_theory.update_custom_external_force call to MD simulation instead
                    # as we don't have access to simulation object here anymore. Uses self.QM_PC_gradient
                    if exit_after_customexternalforce_update is True:
                        print_if_level("OpenMM custom external force updated. Exit requested", self.printlevel,2)
                        #This is used if OpenMM MD is handling forces and dynamics
                        return self.QMenergy-self.extforce_energy, self.QM_PC_gradient

                self.MMenergy, self.MMgradient= self.mm_theory.run(current_coords=current_coords, qmatoms=self.qmatoms, Grad=True)
            else:
                if self.printlevel >= 2:
                    print("QM/MM Grad is false")
                self.MMenergy= self.mm_theory.run(current_coords=current_coords, qmatoms=self.qmatoms)
        else:
            self.MMenergy=0
        print_time_rel(CheckpointTime, modulename='MM step', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
        CheckpointTime = time.time()


        #Final QM/MM Energy. Possible correction for OpenMM external force term
        self.QM_MM_energy= self.QMenergy+self.MMenergy-self.extforce_energy-self.subtractive_correction_E
        if self.printlevel >= 2:
            blankline()
            if self.embedding.lower() == "elstat" or self.embedding.lower() == "emle-elstat":
                print("Note: You are using electrostatic embedding. This means that the QM-energy is actually the polarized QM-energy")
                print("Note: MM energy also contains the QM-MM Lennard-Jones interaction\n")
            energywarning=""
            if self.TruncatedPC is True:
                #if self.TruncatedPCflag is True:
                print("Warning: Truncated PC approximation is active. This means that QM and QM/MM energies are approximate.")
                energywarning="(approximate)"

            print("{:<20} {:>20.12f} {}".format("QM energy: ",self.QMenergy,energywarning))
            print("{:<20} {:>20.12f}".format("MM energy: ", self.MMenergy))
            print("{:<20} {:>20.12f} {}".format("QM/MM energy: ", self.QM_MM_energy,energywarning))
            blankline()
            if self.embedding.lower() == "emle-elstat":
                print("{:<20} {:>20.12f}".format("QM-vac energy: ",E_QMvac))
                print("{:<20} {:>20.12f}".format("QM-PC energy (EMLE): ",E_EMLE))

        #FINAL QM/MM GRADIENT ASSEMBLY
        if Grad is True:
            #If OpenMM external force method then QM/MM gradient is already complete
            #NOTE: Not possible anymore
            if self.openmm_externalforce is True:
                pass
            #    self.QM_MM_gradient = self.MMgradient
            #Otherwise combine
            else:
                #Now assemble full QM/MM gradient
                #print("len(self.QM_PC_gradient):", len(self.QM_PC_gradient))
                #print("len(self.MMgradient):", len(self.MMgradient))
                assert len(self.QM_PC_gradient) == len(self.MMgradient)
                self.QM_MM_gradient=self.QM_PC_gradient+self.MMgradient-self.subtractive_correction_G


            if self.printlevel >=3:
                print("Printlevel >=3: Printing all gradients to disk")
                ash.modules.module_coords.write_coords_all(self.QMgradient_wo_linkatoms, self.qmelems, indices=self.qmatoms, file="QMgradient-without-linkatoms_{}".format(label), description="QM gradient w/o linkatoms {} (au/Bohr):".format(label))
                #Writing QM+Linkatoms gradient
                ash.modules.module_coords.write_coords_all(self.QMgradient, self.qmelems+['L' for i in range(self.num_linkatoms)], indices=self.qmatoms+[0 for i in range(self.num_linkatoms)], file="QMgradient-with-linkatoms_{}".format(label), description="QM gradient with linkatoms {} (au/Bohr):".format(label))
                ash.modules.module_coords.write_coords_all(self.PCgradient, self.mmelems, indices=self.mmatoms, file="PCgradient_{}".format(label), description="PC gradient {} (au/Bohr):".format(label))
                ash.modules.module_coords.write_coords_all(self.QM_PC_gradient, self.elems, indices=self.allatoms, file="QM+PCgradient_{}".format(label), description="QM+PC gradient {} (au/Bohr):".format(label))
                ash.modules.module_coords.write_coords_all(self.MMgradient, self.elems, indices=self.allatoms, file="MMgradient_{}".format(label), description="MM gradient {} (au/Bohr):".format(label))
                ash.modules.module_coords.write_coords_all(self.QM_MM_gradient, self.elems, indices=self.allatoms, file="QM_MMgradient_{}".format(label), description="QM/MM gradient {} (au/Bohr):".format(label))
            if self.printlevel >= 2:
                print(BC.WARNING,BC.BOLD,"------------ENDING QM/MM MODULE-------------",BC.END)
            print_time_rel(module_init_time, modulename='QM/MM run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            return self.QM_MM_energy, self.QM_MM_gradient
        else:
            print_time_rel(module_init_time, modulename='QM/MM run', moduleindex=2, currprintlevel=self.printlevel, currthreshold=1)
            return self.QM_MM_energy



#Micro-iterative QM/MM Optimization
# NOTE: Not ready
#Wrapper around QM/MM run and geometric optimizer for performing microiterative QM/MM opt
# I think this is easiest
# Thiel: https://pubs.acs.org/doi/10.1021/ct600346p
#Look into new: https://pubs.acs.org/doi/pdf/10.1021/acs.jctc.6b00547

def microiter_QM_MM_OPT_v1(theory=None, fragment=None, chargemodel=None, qmregion=None, activeregion=None, bufferregion=None):

    ashexit()
    #1. Calculate single-point QM/MM job and get charges. Maybe get gradient to judge convergence ?
    energy=ash.Singlepoint(theory=theory,fragment=fragment)
    #grab charges
    #update charges
    #2. Change active region so that only MM atoms are in active region
    conv_criteria="something"
    sdf=ash.Optimizer(theory=theory,fragment=fragment, coordsystem='hdlc', maxiter=50, ActiveRegion=False, actatoms=[],
                           convergence_setting=None, conv_criteria=conv_criteria)
    #3. QM/MM single-point with new charges?
    #3b. Or do geometric job until a certain threshold and then do MM again??


#frozen-density micro-iterative QM/MM
def microiter_QM_MM_OPT_v2(theory=None, fragment=None, maxiter=500, qmregion=None, activeregion=None, bufferregion=None,xtbdir=None,xtbmethod='GFN2-xTB'):
    sdf="dsds"
    ashexit()
#xtb instead of charges
# def microiter_QM_MM_OPT_v3(theory=None, fragment=None, maxiter=500, qmregion=None, activeregion=None, bufferregion=None,xtbdir=None,xtbmethod='GFN2-xTB', charge=None, mult=None):
#     ashexit()
#     #Make copy of orig theory
#     orig_theory=copy.deepcopy(theory)
#     # TODO: If BS-spinflipping, use Hsmult instead of regular mul6
#     xtbtheory=ash.xTBTheory(xtbdir=None, charge=charge, mult=mult, xtbmethod=xtbmethod,
#                         runmode='inputfile', numcores=1, printlevel=2)
#     ll_theory=copy.deepcopy(theory)
#     ll_theory.qm_theory=xtbtheory
#     #Convergence criteria
#     loose_conv_criteria = { 'convergence_energy' : 1e-1, 'convergence_grms' : 1e-1, 'convergence_gmax' : 1e-1, 'convergence_drms' : 1e-1,
#                      'convergence_dmax' : 1e-1 }
#     final_conv_criteria = {'convergence_energy' : 1e-6, 'convergence_grms' : 3e-4, 'convergence_gmax' : 4.5e-4, 'convergence_drms' : 1.2e-3,
#                         'convergence_dmax' : 1.8e-3 }


#     #Remove QM-region from actregion, optimize everything else.
#     act_original=copy.deepcopy(act)
#     for i in qmatoms:
#         activeregion.remove(i)


#     for macroiteration in range(0,maxiter):
#         oldHLenergy=Hlenergy
#         print("oldHLenergy:", oldHLenergy)
#         #New Macro-iteration step
#         HLenergy,HLgrad=Singlepoint(theory=orig_theory,fragment=fragment,Grad=True, charge=charge, mult=mult)
#         print("HLenergy:", HLenergy)
#         #Check if HLgrad matches convergence critera for gradient?
#         if macroiteration > 0:
#             #Test step acceptance
#             if HLenergy > oldHLenergy:
#                 #Reject step. Reduce step size, use old geo, not sure how
#                 pass
#             if RMS_Hlgrad < final_conv_criteria['convergence_grms'] and MaxHLgrad < final_conv_criteria['convergence_gmax']:
#                 print("Converged.")
#                 return
#             #Make step using Hlgrad

#         LLenergy,LLgrad=Singlepoint(theory=ll_theory,fragment=fragment,Grad=True, charge=charge, mult=mult)
#         #Compare gradient, calculate G0 correction

#         print("Now starting low-level theory QM/MM microtierative optimization")
#         print("activeregion:", activeregion)
#         print("ll_theory qm theory:", ll_theory.qm_theory)
#         bla=geomeTRICOptimizer(theory=ll_theory,fragment=fragment, coordsystem='hdlc', maxiter=200, ActiveRegion=True, actatoms=activeregion,
#                             conv_criteria=loose_conv_criteria, charge=charge, mult=mult)
#         print("Now starting finallevel theory QM/MM microtierative optimization")
#         print("act_original:", act_original)
#         print("orig_theory qm theory:", orig_theory.qm_theory)
#         final=geomeTRICOptimizer(theory=orig_theory,fragment=fragment, coordsystem='hdlc', maxiter=200, ActiveRegion=True, actatoms=act_original,
#                             conv_criteria=final_conv_criteria, charge=charge, mult=mult)
#         print("Micro-iterative QM/MM opt complete !")
#     return final


#This projects the linkatom force onto the respective QM atom and MM atom
# def linkatom_force_fix(Qcoord, Mcoord, Lcoord, Qgrad,Mgrad,Lgrad):
#     #print("Qcoord:", Qcoord)
#     #print("Mcoord:", Mcoord)
#     #print("Lcoord:", Lcoord)
#     #print("Qgrad:", Qgrad)
#     #print("Mgrad:", Mgrad)
#     #print("Lgrad:", Lgrad)
#     #QM1-L and QM1-MM1 distances
#     QLdistance=ash.modules.module_coords.distance(Qcoord,Lcoord)
#     #print("QLdistance:", QLdistance)
#     MQdistance=ash.modules.module_coords.distance(Mcoord,Qcoord)
#     #print("MQdistance:", MQdistance)
#     #B and C: a 3x3 arrays
#     B=np.zeros([3,3])
#     C=np.zeros([3,3])
#     for i in range(0,3):
#         for j in range(0,3):
#             B[i,j]=-1*QLdistance*(Mcoord[i]-Qcoord[i])*(Mcoord[j]-Qcoord[j]) / (MQdistance*MQdistance*MQdistance)
#     for i in range(0,3):
#         B[i,i] = B[i,i] + QLdistance / MQdistance
#     for i in range(0,3):
#         for j in range(0,3):
#             C[i,j]= -1 * B[i,j]
#     for i in range(0,3):
#         C[i,i] = C[i,i] + 1.0

#     #Multiplying C matrix with Linkatom gradient
#     #temp
#     g_x=C[0,0]*Lgrad[0]+C[0,1]*Lgrad[1]+C[0,2]*Lgrad[2]
#     g_y=C[1,0]*Lgrad[0]+C[1,1]*Lgrad[1]+C[1,2]*Lgrad[2]
#     g_z=C[2,0]*Lgrad[0]+C[2,1]*Lgrad[1]+C[2,2]*Lgrad[2]

#     #print("g_x:", g_x)
#     #print("g_y:", g_y)
#     #print("g_z:", g_z)

#     #Multiplying B matrix with Linkatom gradient
#     gg_x=B[0,0]*Lgrad[0]+B[0,1]*Lgrad[1]+B[0,2]*Lgrad[2]
#     gg_y=B[1,0]*Lgrad[0]+B[1,1]*Lgrad[1]+B[1,2]*Lgrad[2]
#     gg_z=B[2,0]*Lgrad[0]+B[2,1]*Lgrad[1]+B[2,2]*Lgrad[2]

#     #print("gg_x:", gg_x)
#     #print("gg_y:", gg_y)
#     #print("gg_z:", gg_z)
#     #QM atom gradient
#     #print("Qgrad before:", Qgrad)
#     #print("Lgrad:", Lgrad)
#     #print("C: ", C)
#     #print("B:", B)
#     #Multiply grad by C-diagonal
#     #Qgrad[0] = Qgrad[0]*C[0][0]
#     #Qgrad[1] = Qgrad[1]*C[1][1]
#     #Qgrad[2] = Qgrad[2]*C[2][2]
#     Qgrad[0]=Qgrad[0]+g_x
#     Qgrad[1]=Qgrad[1]+g_y
#     Qgrad[2]=Qgrad[2]+g_z
#     #print("Qgrad after:", Qgrad)
#     #MM atom gradient
#     #print("Mgrad before", Mgrad)
#     #Mgrad[0] = Mgrad[0]*B[0][0]
#     #Mgrad[1] = Mgrad[1]*B[1][1]
#     #Mgrad[2] = Mgrad[2]*B[2][2]
#     Mgrad[0]=Mgrad[0]+gg_x
#     Mgrad[1]=Mgrad[1]+gg_y
#     Mgrad[2]=Mgrad[2]+gg_z
#     #print("Mgrad after:", Mgrad)

#     return Qgrad,Mgrad

def fullindex_to_qmindex(fullindex,qmatoms):
    qmindex=qmatoms.index(fullindex)
    return qmindex


#Grab resid column from PDB-file and return list of resids
# NOTE: New resid-indices are used to avoid problem of PDB-file having
# repeating sequences of resids, additional chains or segments
def grab_resids_from_pdbfile(pdbfile):
    resids=[] #New list of resid indices, starting from 0
    actual_resids=[] #Actual resid values from PDB-file, used to check if resid has changed
    indexcount=0 #This will be used to define residues
    with open(pdbfile) as f:
        for line in f:
            if 'ATOM' in line or 'HETATM' in line:
                #Based on: https://cupnet.net/pdb-format/
                resid_part=int(line[22:26].replace(" ",""))
                #Very first atom and first residue
                if len(resids) == 0:
                    resids.append(indexcount)
                    actual_resids.append(resid_part)
                #Checking if resid in PDB-file is the same
                elif resid_part == actual_resids[-1]:
                    resids.append(indexcount)
                    actual_resids.append(resid_part)
                # Resid changed, meaning new residue
                else:
                    indexcount+=1
                    #New residue
                    resids.append(indexcount)
                    actual_resids.append(resid_part)

    return resids

#Grab resid column from PSF-file and return list of resids
# NOTE: New resid-indices are used to avoid problem of PSF-file having
# repeating sequences of resids, additional chains or segments
def grab_resids_from_psffile(psffile):
    resids=[] #New list of resid indices, starting from 0
    actual_resids=[] #Actual resid values from PSF-file, used to check if resid has changed
    indexcount=0 #This will be used to define residues
    #resnames=[]
    with open(psffile) as f:
        for line in f:
            if 'REMARKS' in line:
                continue
            if len(line.split()) > 8:
                resname_part=line.split()[3]
                resid_part=int(line.split()[2])
                #resnames.append(resname_part)
                #Very first atom and first residue
                if len(resids) == 0:
                    resids.append(indexcount)
                    actual_resids.append(resid_part)
                #Checking if resid in PDB-file is the same
                elif resid_part == actual_resids[-1]:
                    resids.append(indexcount)
                    actual_resids.append(resid_part)
                # Resid changed, meaning new residue
                else:
                    indexcount+=1
                    #New residue
                    resids.append(indexcount)
                    actual_resids.append(resid_part)
    return resids

#Read atomic charges present in PSF-file. assuming Xplor format
def read_charges_from_psf(file):
    charges=[]
    grab=False
    with open(file) as f:
        for line in f:
            if len(line.split()) == 9:
                if 'REMARKS' not in line:
                    grab=True
            if len(line.split()) < 8:
                grab=False
            if 'NBOND' in line:
                return charges
            if grab is True:
                charge=float(line.split()[6])
                charges.append(charge)
    return charges

#Define active region based on radius from an origin atom.
#Requires fragment (for coordinates) and residue information from either:
# 1. resids list inside OpenMMTheory object
# 2. residues taken from PDB-file
# 3. residues taken from PSF-file

def actregiondefine(pdbfile=None, mmtheory=None, psffile=None, fragment=None, radius=None, originatom=None):

    print_line_with_mainheader("ActregionDefine")

    #Checking if proper information has been provided
    if radius == None or originatom == None:
        print("actregiondefine requires radius and originatom keyword arguments")
        ashexit()
    if pdbfile == None and fragment == None:
        print("actregiondefine requires either fragment or pdbfile arguments (for coordinates)")
        ashexit()
    if pdbfile == None and mmtheory == None and psffile == None:
        print("actregiondefine requires either pdbfile, psffile or mmtheory arguments (for residue topology information)")
        ashexit()

    #Creating fragment from pdbfile
    if fragment == None:
        print("No ASH fragment provided. Creating ASH fragment from PDBfile")
        fragment = Fragment(pdbfile=pdbfile, printlevel=1)

    print("Radius:", radius)
    print("Origin atom: {} ({})".format(originatom,fragment.elems[originatom]))
    print("Will find all atoms within {} Å from atom: {} ({})".format(radius,originatom,fragment.elems[originatom]))
    print("Will select all whole residues within region and export list")
    if mmtheory != None:
        if mmtheory.__class__.__name__ == "NonBondedTheory":
            print("MMtheory: NonBondedTheory currently not supported.")
            ashexit()
        if not mmtheory.resids :
            print(BC.FAIL,"mmtheory.resids list is empty! Something wrong with OpenMMTheory setup. Exiting",BC.END)
            ashexit()
        #Defining list of residue from OpenMMTheory object
        resids=mmtheory.resids
    elif psffile != None:
        print("PSF-file provided. Using residue information")
        resids = grab_resids_from_psffile(psffile)
    else:
        print("PDB-file provided. Using residue information")
        #No mmtheory but PDB file should have been provided
        #Defining resids list from PDB-file
        #NOTE: Call grab_resids_from_pdbfile
        resids = grab_resids_from_pdbfile(pdbfile)

    origincoords=fragment.coords[originatom]
    print("Origin-atom coordinates:", origincoords)
    #print("resids:", resids)
    act_indices=[]
    #print("resids:", resids)
    for index,allc in enumerate(fragment.coords):
        #print("index:", index)
        #print("allc:", allc)
        dist=ash.modules.module_coords.distance(origincoords,allc)
        if dist < radius:
            #Get residue ID for this atom index
            resid_value=resids[index]
            #Get all residue members (atom indices)
            resid_members = [i for i, x in enumerate(resids) if x==resid_value]
            #Adding to act_indices list unless already added
            for k in resid_members:
                if k not in act_indices:
                    act_indices.append(k)

    #Only unique and sorting:
    print("act_indices:", act_indices)
    act_indices = np.unique(act_indices).tolist()

    #Print indices to output
    #Print indices to disk as file
    writelisttofile(act_indices, "active_atoms")
    #Print information on how to use
    print("Active region size:", len(act_indices))
    print("Active-region indices written to file: active_atoms")
    print("The active_atoms list  can be read-into Python script like this:	 actatoms = read_intlist_from_file(\"active_atoms\")")
    #Print XYZ file with active region shown
    ash.modules.module_coords.write_XYZ_for_atoms(fragment.coords,fragment.elems, act_indices, "ActiveRegion")
    print("Wrote Active region XYZfile: ActiveRegion.xyz  (inspect with visualization program)")
    return act_indices


# General QM-PC gradient calculation
def General_QM_PC_gradient(qm_coords,qm_nuc_charges,mol,mm_coords,mm_charges,dm):
    print("not ready")
    exit()
    if dm.shape[0] == 2:
        dmf = dm[0] + dm[1] #unrestricted
    else:
        dmf=dm
    # The interaction between QM atoms and MM particles
    # \sum_K d/dR (1/|r_K-R|) = \sum_K (r_K-R)/|r_K-R|^3
    #qm_coords = mol.atom_coords()
    #qm_charges = mol.atom_charges()
    dr = qm_coords[:,None,:] - mm_coords
    r = np.linalg.norm(dr, axis=2)
    g = np.einsum('r,R,rRx,rR->Rx', qm_nuc_charges, mm_charges, dr, r**-3)
    # The interaction between electron density and MM particles
    # d/dR <i| (1/|r-R|) |j> = <i| d/dR (1/|r-R|) |j> = <i| -d/dr (1/|r-R|) |j>
    #   = <d/dr i| (1/|r-R|) |j> + <i| (1/|r-R|) |d/dr j>
    for i, q in enumerate(mm_charges):
        with mol.with_rinv_origin(mm_coords[i]):
            v = mol.intor('int1e_iprinv')
        f =(np.einsum('ij,xji->x', dmf, v) +
            np.einsum('ij,xij->x', dmf, v.conj())) * -q
        g[i] += f
    return g


# This projects the linkatom force onto the respective QM atom and MM atom
def linkatom_force_adv(Qcoord, Mcoord, Lcoord, Lgrad):
    #print("Lgrad (Eh/Bohr):", Lgrad)
    # QM1-L and QM1-MM1 distances
    QLdistance=ash.modules.module_coords.distance(Qcoord,Lcoord)*ash.constants.ang2bohr
    #print("QLdistance (Bohr):", QLdistance)
    MQdistance=ash.modules.module_coords.distance(Mcoord,Qcoord)*ash.constants.ang2bohr
    #print("MQdistance (Bohr):", MQdistance)
    # Coords in Bohr
    Mcoord = Mcoord*ash.constants.ang2bohr
    Qcoord = Qcoord*ash.constants.ang2bohr
    #print("Qcoord (Bohr):", Qcoord)
    #print("Mcoord (Bohr):", Mcoord)
    # B and C: a 3x3 arrays
    B=np.zeros([3,3])
    C=np.zeros([3,3])
    for i in range(0,3):
        for j in range(0,3):
            B[i,j]=-1*QLdistance*(Mcoord[i]-Qcoord[i])*(Mcoord[j]-Qcoord[j]) / (MQdistance*MQdistance*MQdistance)
    for i in range(0,3):
        B[i,i] = B[i,i] + QLdistance / MQdistance
    for i in range(0,3):
        for j in range(0,3):
            C[i,j]= -1 * B[i,j]
    for i in range(0,3):
        C[i,i] = C[i,i] + 1.0

    # Multiplying C matrix with Linkatom gradient
    g_x=float(C[0,0]*Lgrad[0]+C[0,1]*Lgrad[1]+C[0,2]*Lgrad[2])
    g_y=float(C[1,0]*Lgrad[0]+C[1,1]*Lgrad[1]+C[1,2]*Lgrad[2])
    g_z=float(C[2,0]*Lgrad[0]+C[2,1]*Lgrad[1]+C[2,2]*Lgrad[2])

    # Multiplying B matrix with Linkatom gradient
    gg_x=float(B[0,0]*Lgrad[0]+B[0,1]*Lgrad[1]+B[0,2]*Lgrad[2])
    gg_y=float(B[1,0]*Lgrad[0]+B[1,1]*Lgrad[1]+B[1,2]*Lgrad[2])
    gg_z=float(B[2,0]*Lgrad[0]+B[2,1]*Lgrad[1]+B[2,2]*Lgrad[2])

    # Return QM1_gradient and MM1_gradient contribution (to be added)
    return [g_x,g_y,g_z],[gg_x,gg_y,gg_z]

# Should be what ORCA uses
def linkatom_force_lever(Qcoord, Mcoord, Lcoord, Lgrad):
    # QM1-L and QM1-MM1 distances
    QLdistance=ash.modules.module_coords.distance(Qcoord,Lcoord)
    MQdistance=ash.modules.module_coords.distance(Mcoord,Qcoord)
    #scaling factor
    scal = QLdistance/MQdistance
    gradMM = Lgrad * scal
    gradQM = Lgrad*(1.0-scal)
    return gradQM, gradMM

# simplistic, unused 
# Disabled: small numerical issue
# def linkatom_force_chainrule(Qcoord, Mcoord, Lcoord, Lgrad):
#     # QM1-L and QM1-MM1 distances
#     QLdistance=ash.modules.module_coords.distance(Qcoord,Lcoord)*ash.constants.ang2bohr
#     vec = (Mcoord - Qcoord)*ash.constants.ang2bohr
#     R2 = vec[0]*vec[0]+vec[1]*vec[1]+vec[2]*vec[2]
#     oneR = 1.0 / math.sqrt(R2)
#     lnk_dis_oneR = QLdistance*oneR
#     vec = vec*oneR
#     dotprod = Lgrad[0]*(-1)*vec[0]+Lgrad[1]*(-1)*vec[1]+Lgrad[2]*(-1)*vec[2]
#     forcemod=np.zeros(3)
#     forcemod[0] = lnk_dis_oneR*(-1*Lgrad[0]-(dotprod*vec[0])) 
#     forcemod[1] = lnk_dis_oneR*(-1*Lgrad[1]-(dotprod*vec[1])) 
#     forcemod[2] = lnk_dis_oneR*(-1*Lgrad[2]-(dotprod*vec[2]))
#     #Returning forcemod as QM1 and MM1 contributions
#     # subtract from QM1,  add to MM1
#     return -1*forcemod,forcemod


# Convenient function to calculate and decompose the QM/MM energy of a system and QMMMTheory object
def compute_decomposed_QM_MM_energy(fragment=None, theory=None):

    print_line_with_mainheader("Decomposed QM/MM Energy Calculation")

    if isinstance(theory, QMMMTheory) is False:
        print("Please provide a QMMMTheory object as theory.")
        ashexit()
    #if mm_theory is None:
    #    print("Please provide a MMTheory object as mm_theory.")
    #    ashexit()
    if theory.qm_charge is None or theory.qm_mult is None:
        print("Please define qm_charge and qm_mult attributes in the QMMMtheory object")
        ashexit()


    #Single-point energy calculation of QM/MM object
    theory.printlevel=0
    result = ash.Singlepoint(theory=theory, fragment=fragment, printlevel=0)

    # Grabbing the basic terms (the ones always calculated)
    E_QM_MM_tot = result.energy
    E_QM_pol = result.qm_energy
    E_MM_mod = result.mm_energy

    # Extra calculation to decompose E_MM_mod into pure E_MM and QM-MM vdw terms
    #Updating MM theory: etting LJ part of QM-sites to zero. and recalculating MM part
    theory.mm_theory.update_LJ_epsilons(theory.qmatoms, [0.0 for i in theory.qmatoms])
    result_MM_mod2 = ash.Singlepoint(theory=theory.mm_theory, fragment=fragment, charge=0, mult=1, printlevel=0)
    #Taking the difference in MM energies: will be the QM-MM Lennard-Jones contribution
    E_QM_MM_vdw = E_MM_mod - result_MM_mod2.energy

    # QM-MM bonded (covalent) term
    print("WARNING: QM-MM bonded term not implemented yet. Setting to zero.")
    print("This means that the MM term still contains the QM-MM bonded contribution")
    E_QM_MM_bond=0.0

    E_MM_pure=result_MM_mod2.energy


    ######################################
    # Extra calculation to decompose E_QM_pol into pure E_QM and elstatc energy
    #Defining a mechanical QM/MM object for the purpose of getting the pure QM-energy (no polarization)
    QM_MM_mech = QMMMTheory(fragment=fragment, qm_theory=theory.qm_theory, mm_theory=theory.mm_theory, qmatoms=theory.qmatoms, 
                            embedding='mech', qm_charge=theory.qm_charge, qm_mult=theory.qm_mult, printlevel=0,
                            unusualboundary=theory.unusualboundary, excludeboundaryatomlist=theory.excludeboundaryatomlist)

    #Single-point energy calculation of mechanical QM/MM object. Taking only QM-energy
    result_mech = ash.Singlepoint(theory=QM_MM_mech, fragment=fragment, printlevel=0)
    E_QM_pure=result_mech.qm_energy
    E_QM_MM_elstat = E_QM_pol - E_QM_pure

    #Defining the total coupling term
    E_coupling = E_QM_MM_elstat + E_QM_MM_vdw + E_QM_MM_bond

    #Sanity check
    assert E_QM_MM_tot - (E_QM_pol+ E_MM_mod) < 1e-6
    assert E_QM_MM_tot - (E_QM_pure + E_MM_pure + E_coupling) < 1e-6

    print()
    print("="*70)
    print("The standard QM/MM energy terms that ASH always prints:")
    print("-"*70)
    print("E_QM/MM (Total QM/MM energy):", E_QM_MM_tot)
    print("E_QM^pol (polarized QM-energy):", E_QM_pol)
    print("E_MM^mod (MM-energy with QM-MM vdw contribution)", E_MM_mod)
    print("-"*70)
    print("The decomposed terms:")
    print("-"*70)
    print("E_QM/MM (Total QM/MM energy):", E_QM_MM_tot)
    print("E_QM (The pure QM energy)", E_QM_pure)
    print("E_MM (The pure MM energy)", E_MM_pure)
    print("E_coupling (QM-MM total coupling energy)", E_coupling)
    print("E_QM-MM_elstat (QM-MM elstat coupling energy)", E_QM_MM_elstat)
    print("E_QM-MM_vdw (the QM-MM vdw coupling energy)", E_QM_MM_vdw)
    print("E_QM_MM_bond (the QM-MM covalent coupling energy)", E_QM_MM_bond)
    print("="*70)
    print()
