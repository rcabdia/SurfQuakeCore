#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 17 20:26:28 2019

@author: robertocabieces
"""

import platform
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import os
from obspy import read_events, Catalog
from obspy.core.event import Origin
from surfquakecore import FOC_MEC_BASH_PATH
from surfquakecore.binaries import BINARY_FOCMEC_DIR
from surfquakecore.first_polarity import focmecobspy
from surfquakecore.utils.obspy_utils import ObspyUtil
from surfquakecore.utils.subprocess_utils import exc_cmd
import re

class FirstPolarity:

    def __init__(self):
        """
        Manage FOCMEC files for run nll program.

        Important: The  obs_file_path is provide by the class :class:`PickerManager`.

        :param obs_file_path: The file path of pick observations.
        """


    @staticmethod
    def find_hyp_files(working_directory):

        obsfiles = []
        pattern = re.compile(r'.*\.grid0\.loc\.hyp$')  # Match files ending with ".grid0.loc.hyp"

        for top_dir, _, files in os.walk(working_directory):
            for file in files:
                # Exclude files starting with "._" or containing "sum"
                if file.startswith("._") or "sum" in file:
                    continue

                # If the file matches the desired pattern, add it to the list
                if pattern.match(file):
                    obsfiles.append(os.path.join(top_dir, file))

        # Remove specific file "location.sum.grid0.loc.hyp" from the results, if it exists
        obsfiles = [file for file in obsfiles if not file.endswith("location.sum.grid0.loc.hyp")]

        return obsfiles

    @staticmethod
    def check_no_empty(file_path):
        count = 0
        with open(file_path, 'r') as file:
            for line in file:
                if line.strip():  # Check if the line contains characters (ignoring whitespace)
                    count += 1
                if count > 4:
                    return True
        return False
    @staticmethod
    def __validate_dir(dir_path):
        if not os.path.isdir(dir_path):
            raise FileNotFoundError("The dir {} doesn't exist.".format(dir_path))

    @property
    def root_path(self):
        root_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "location_output")
        self.__validate_dir(root_path)
        return root_path

    @property
    def get_loc_dir(self):
        loc_dir = os.path.join(self.root_path, "loc")
        self.__validate_dir(loc_dir)
        return loc_dir

    @property
    def get_foc_dir(self):
        first_polarity_dir = os.path.join(self.root_path, "first_polarity")
        self.__validate_dir(first_polarity_dir)
        return first_polarity_dir

    def get_dataframe(self, location_file):
        Station = []
        Az = []
        Dip = []
        Motion = []
        df = pd.read_csv(location_file, sep=r"\s+", skiprows=17)
        for i in range(len(df)):
            if df.iloc[i].RAz > 0:
                sta = str(df.iloc[i].PHASE)
                if len(sta) >= 5:
                    sta = sta[0:4]
                az = df.iloc[i].SAzim
                dip = df.iloc[i].RAz
                m = df.iloc[i].Pha
                ph = str(df.iloc[i].On)

                if dip >= 90:   # upgoing ray: antipode on the lower hemisphere
                    dip = 180 - dip
                    az = (az + 180) % 360

                if ph[0] == "P" and m != "?":
                    Az.append(az)
                    Dip.append(dip)
                    Motion.append(m)
                    Station.append(sta)

                if ph[0] == "S" and m != "?":
                    Az.append(az)
                    Dip.append(dip)
                    Motion.append(m)
                    Station.append(sta)

        return Station, Az, Dip, Motion

    def get_NLL_info(self):
        location_file = os.path.join(self.get_loc_dir, "last.hyp")
        if os.path.isfile(location_file):
            cat = read_events(location_file)
            event = cat[0]
            origin = event.origins[0]
            return origin
        else:
            raise FileNotFoundError("The file {} doesn't exist. Please, run location".format(location_file))

    def _clean_focmec_workdir(self, dir_path):
        """
        Remove only transient files in the focmec working directory.
        Keeps the 'output' subfolder and anything inside it.
        """
        workdir = Path(dir_path)

        # Files focmec or your pipeline recreate every run
        transient_files = [
            "test.inp",  # your generated input
            "focmec_run",  # the script you feed to focmec
            "mechanism.out",  # focmec output in workdir
            "focmec.lst",  # focmec output in workdir
            "log.txt",  # your run log
        ]

        # Remove known transient files if present
        for name in transient_files:
            p = workdir / name
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass  # best-effort cleanup; ignore locked/missing files

        # Optional: clear generic temp patterns in the workdir (but not in output/)
        for pattern in ("*.tmp", "*.temp", "*~"):
            for p in workdir.glob(pattern):
                # be extra safe; don't touch subdirectories
                if p.is_file():
                    try:
                        p.unlink()
                    except Exception:
                        pass

        # IMPORTANT: do NOT remove the 'output' folder.
        # If you previously had code like shutil.rmtree(workdir), delete it.
    def create_input(self, file_last_hyp, header):
        Station, Az, Dip, Motion = self.get_dataframe(file_last_hyp)

        one_level_up = os.path.dirname(file_last_hyp)
        two_levels_up = os.path.dirname(one_level_up)
        dir_path = os.path.join(two_levels_up, "first_polarity")

        if not os.path.isdir(dir_path):
            os.makedirs(dir_path)

        # Clean only transient files; keep prior outputs
        self._clean_focmec_workdir(dir_path)

        temp_file = os.path.join(dir_path, "test.inp")
        N = len(Station)

        with open(temp_file, 'wt') as f:
            f.write(header)
            f.write("\n")
            for j in range(N):
                f.write("{:4s}  {:6.2f}  {:6.2f}{:1s}\n".format(Station[j], Az[j], Dip[j], Motion[j]))

        # Now move the template running to the first_polarity folder
        shutil.copy(FOC_MEC_BASH_PATH, dir_path)

        return temp_file

    def clean_output_folder_focmec(self, dir_path):

        """
        Cleans the destination folder and creates symbolic links for all files in the source folder.

        Args:
        destination_folder (str): Path to the destination folder.
        source_folder (str): Path to the source folder.

        """

        # Clean the destination folder
        for item in os.listdir(dir_path):
            item_path = os.path.join(dir_path, item)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)  # Remove files or symbolic links
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)  # Remove

    def run_focmec_csh(self):
         #old_version, need bash or csh
         command=os.path.join(self.get_foc_dir, 'rfocmec_UW')
         exc_cmd(command)

    def _avoid_clobber(self, dest: Path) -> Path:
        """
        Return a unique path by appending __N if 'dest' already exists.
        Example: name.ext -> name__1.ext -> name__2.ext ...
        """
        if not dest.exists():
            return dest
        i = 1
        while True:
            candidate = dest.with_name(f"{dest.stem}__{i}{dest.suffix}")
            if not candidate.exists():
                return candidate
            i += 1

    def run_focmec(self, input_focmec_path, num_wrong_polarities, new_output_path=None, max_solutions=1000):
        """
        :param num_wrong_polarities: allowed (weighted) P polarity errors
        :param max_solutions: FOCMEC stops after this many acceptable solutions. If it is reached, the search
            of the B axis is not complete and part of the possible mechanisms is never tested.
        """
        input_focmec_path = Path(input_focmec_path).resolve()
        workdir = input_focmec_path.parent  # run where the .inp and focmec_run live

        # Binary
        command = os.path.join(BINARY_FOCMEC_DIR, 'focmec')
        if not Path(command).exists():
            raise FileNotFoundError(f"focmec binary not found at: {command}")

        # Output dir
        output_path = Path(new_output_path).resolve() if new_output_path else (workdir / "output")
        output_path.mkdir(parents=True, exist_ok=True)

        # Script that feeds focmec (here-doc content)
        focmec_bash_path = workdir / "focmec_run"

        # Update the focmec_run with the desired wrong polarities and maximum number of solutions
        self.edit_focmec_run(num_wrong_polarities, str(focmec_bash_path), max_solutions=max_solutions)

        # Ensure the input file is in the working directory (focmec expects relative names)
        if input_focmec_path.parent != workdir:
            shutil.copy2(str(input_focmec_path), str(workdir))

        # Run focmec with stdin = focmec_run, in a known cwd
        log_file = workdir / "log.txt"
        with open(focmec_bash_path, "rb") as stdin_f, open(log_file, "wb") as log:
            p = subprocess.Popen(
                [command],
                stdin=stdin_f,
                stdout=log,
                stderr=subprocess.PIPE,
                cwd=str(workdir)
            )
            _, errs = p.communicate()  # no timeout for robustness

        if p.returncode != 0:
            raise RuntimeError(
                f"focmec exited with code {p.returncode}. Stderr:\n{errs.decode(errors='replace')}"
            )

        # Files that focmec writes (IN THIS WORKDIR)
        mechanism_out = workdir / "mechanism.out"
        focmec_lst = workdir / "focmec.lst"
        test_inp = workdir / "test.inp"  # if focmec writes/echoes an input copy

        # Parse the .lst to build an output base name (expects the file to be in workdir)
        if not focmec_lst.exists():
            raise FileNotFoundError(f"Expected focmec output not found: {focmec_lst}")

        with open(focmec_lst, "r", errors="replace") as f:
            if "Reached chosen maximum" in f.read():
                print(f"[WARNING] FOCMEC reached the maximum of {max_solutions} solutions: the search is not "
                      f"complete. Increase the maximum number of solutions (-m, --max_solutions) "
                      f"or reduce the allowed errors (-a).")


        try:
            output_ref = FirstPolarity.extract_name(str(focmec_lst))
            file_output_name = (
                f"{output_ref['date'].replace('/', '-')}_"
                f"{output_ref['time'].replace(':', '_')}"
            )
            # If you prefer location-based naming, replace the above stem accordingly.
        except Exception as e:
            raise ValueError(f"Failed to construct output name from {focmec_lst}: {e}")

        # -----------------------------
        # SAFE MOVES (no overwriting)
        # -----------------------------
        moved_paths = {}

        if mechanism_out.exists():
            dest_out = self._avoid_clobber(output_path / f"{file_output_name}.out")
            shutil.move(str(mechanism_out), str(dest_out))
            moved_paths["out"] = dest_out

        dest_lst = self._avoid_clobber(output_path / f"{file_output_name}.lst")
        shutil.move(str(focmec_lst), str(dest_lst))
        moved_paths["lst"] = dest_lst

        if log_file.exists():
            dest_log = self._avoid_clobber(output_path / f"{file_output_name}.txt")
            shutil.move(str(log_file), str(dest_log))
            moved_paths["log"] = dest_log

        if test_inp.exists():
            dest_inp = self._avoid_clobber(output_path / f"{file_output_name}.inp")
            shutil.move(str(test_inp), str(dest_inp))
            moved_paths["inp"] = dest_inp

        return moved_paths


    def extract_focmec_info(self, focmec_path):
        catalog: Catalog = focmecobspy._read_focmec(focmec_path)
        # TODO Change to read_events in new version of ObsPy >= 1.2.0
        #catalog = read_events(os.path.join(self.get_foc_dir, 'focmec.lst'),format="FOCMEC")
        #plane_a = catalog[0].focal_mechanisms[0].nodal_planes.nodal_plane_1
        focal_mechanism = self.__get_minimum_misfit(catalog[0].focal_mechanisms)
        return catalog, focal_mechanism

    CATALOG_COLUMNS = ["date_id", "latitude", "longitude", "depth_km",
                       "plane_1_strike", "plane_1_dip", "plane_1_slip_rake",
                       "plane_2_strike", "plane_2_dip", "plane_2_slip_rake",
                       "P_axis_trend", "P_axis_plunge", "T_axis_trend", "T_axis_plunge",
                       "misfit", "number_of_polarities", "azimuthal_gap", "number_of_solutions",
                       "number_of_best_solutions", "axes_spread"]

    def solution_summary(self, focmec_lst):
        """
        Origin and preferred (minimum misfit) solution of a FOCMEC .lst file.

        :param focmec_lst: path to the .lst file written by run_focmec
        :return: dict with the keys of CATALOG_COLUMNS, or None if the file has no solution
        """
        from obspy import UTCDateTime

        ref = FirstPolarity.extract_name(focmec_lst)
        cat, _ = self.extract_focmec_info(focmec_lst)
        if ref is None or len(cat) == 0 or len(cat[0].focal_mechanisms) == 0:
            return None
        solutions = cat[0].focal_mechanisms
        focal_mechanism, n_best, spread = self.preferred_solution(solutions)

        origin_time = UTCDateTime.strptime(f"{ref['date']} {ref['time']}", "%d/%m/%Y %H:%M:%S.%f")
        plane_1 = focal_mechanism.nodal_planes.nodal_plane_1
        plane_2 = focal_mechanism.nodal_planes.nodal_plane_2
        extra = self.parse_solution_block(focal_mechanism.comments[0]["text"])
        p_axis = extra.get("P,T", {})  # first pair of the "Trend, Plunge of P,T" line
        t_axis = extra.get("P,N", {})  # second pair

        return {"date_id": origin_time.strftime("%Y-%m-%d %H:%M:%S.%f"),
                "latitude": ref["latitude"], "longitude": ref["longitude"], "depth_km": ref["depth_km"],
                "plane_1_strike": plane_1.strike, "plane_1_dip": plane_1.dip, "plane_1_slip_rake": plane_1.rake,
                "plane_2_strike": plane_2.strike if plane_2 else None,
                "plane_2_dip": plane_2.dip if plane_2 else None,
                "plane_2_slip_rake": plane_2.rake if plane_2 else None,
                "P_axis_trend": p_axis.get("Trend"), "P_axis_plunge": p_axis.get("Plunge"),
                "T_axis_trend": t_axis.get("Trend"), "T_axis_plunge": t_axis.get("Plunge"),
                "misfit": focal_mechanism.misfit,
                "number_of_polarities": focal_mechanism.station_polarity_count,
                "azimuthal_gap": focal_mechanism.azimuthal_gap,
                "number_of_solutions": len(solutions),
                "number_of_best_solutions": n_best,
                "axes_spread": spread}

    @staticmethod
    def _axis_vector(trend, plunge):
        """Unit vector (north, east, down) of an axis given by trend and plunge in degrees."""
        t, p = np.radians(trend), np.radians(plunge)
        return np.array([np.cos(p) * np.cos(t), np.cos(p) * np.sin(t), np.sin(p)])

    def preferred_solution(self, solutions):
        """
        FOCMEC gives all the solutions with an acceptable number of polarity errors, without a preferred one.
        Among the solutions with the minimum misfit, take the most central one: the solution whose P and T axes
        are closest to the mean P and T axes of that group.

        :param solutions: list of obspy FocalMechanism (one .lst file)
        :return: (preferred FocalMechanism, number of minimum-misfit solutions,
                  mean angle in degrees between the P and T axes of the group and those of the preferred solution)
        """
        misfits = [s.misfit for s in solutions]
        if any(m is None for m in misfits):
            best = list(solutions)  # no misfit information: use all the solutions
        else:
            best = [s for s in solutions if np.isclose(s.misfit, min(misfits))]

        p_axes, t_axes, valid = [], [], []
        for s in best:
            extra = self.parse_solution_block(s.comments[0]["text"])
            if "P,T" in extra and "P,N" in extra:
                p_axes.append(self._axis_vector(extra["P,T"]["Trend"], extra["P,T"]["Plunge"]))
                t_axes.append(self._axis_vector(extra["P,N"]["Trend"], extra["P,N"]["Plunge"]))
                valid.append(s)
        if not valid:
            return best[0], len(best), None

        p_axes, t_axes = np.array(p_axes), np.array(t_axes)

        def mean_axis(v):
            # axes have no sign: principal eigenvector of the orientation tensor
            w, e = np.linalg.eigh(v.T @ v)
            return e[:, -1]

        p_mean, t_mean = mean_axis(p_axes), mean_axis(t_axes)
        ang_p = np.degrees(np.arccos(np.clip(np.abs(p_axes @ p_mean), 0, 1)))
        ang_t = np.degrees(np.arccos(np.clip(np.abs(t_axes @ t_mean), 0, 1)))
        i = int(np.argmin(ang_p + ang_t))

        # spread of the group around the preferred solution
        sp = np.degrees(np.arccos(np.clip(np.abs(p_axes @ p_axes[i]), 0, 1)))
        st = np.degrees(np.arccos(np.clip(np.abs(t_axes @ t_axes[i]), 0, 1)))
        spread = float(np.mean((sp + st) / 2))
        return valid[i], len(best), spread

    def write_catalog(self, focmec_lst_files, output_file):
        """
        Write one line per event (preferred solution of each .lst file), sorted by origin time.
        The table can be used as the focal mechanisms file of the source parameters (date_id, plane_1_*).

        :param focmec_lst_files: list of .lst files written by run_focmec
        :param output_file: path to the catalog (semicolon separated)
        :return: the catalog as a DataFrame
        """
        rows = []
        for lst in focmec_lst_files:
            try:
                row = self.solution_summary(lst)
            except Exception as e:
                print(f"Catalog: cannot read {lst}: {e}")
                continue
            if row is None:
                print(f"Catalog: no solution in {lst}")
                continue
            rows.append(row)

        df = pd.DataFrame(rows, columns=self.CATALOG_COLUMNS)
        df = df.sort_values("date_id").reset_index(drop=True)
        df.to_csv(output_file, sep=";", index=False)
        print(f"Focal mechanism catalog with {len(df)} events written to {output_file}")
        return df

    def __get_minimum_misfit(self, focal_mechanism):
        mismifits = []
        for i, focal in enumerate(focal_mechanism):
            if focal.misfit is not None:
                mismifits.append(focal.misfit)
        if len(mismifits)>0:
            index = mismifits.index(min(mismifits))
            return focal_mechanism[index]
        else:
            return None

    def edit_focmec_run(self, new_float_value, focmec_bash_path, max_solutions=None):
        """
        Edits a specific line in the text file to update the float value and writes it to a new location.

        Parameters:
            input_path (str): The path to the input template file.
            output_path (str): The path to save the modified file.
            new_float_value (float): The new float value to replace in the specific line.
            max_solutions (int): if given, the maximum number of acceptable solutions.
        """

        #output_path = os.path.join(os.path.dirname(FOC_MEC_BASH_PATH), "focmec_run")
        # Read the file and store its content
        with open(focmec_bash_path, 'r') as file:
            lines = file.readlines()

        # Edit the specific line containing "allowed P polarity erors..[0]"
        for i, line in enumerate(lines):
            if "allowed P polarity erors" in line:
                # Split the line and replace the float value at the beginning
                parts = line.split()
                parts[0] = f"{new_float_value:.1f}"  # Format the float with one decimal place
                lines[i] = " ".join(parts) + '\n'  # Reconstruct the line
            elif max_solutions is not None and "exit after this many acceptable solutions" in line:
                parts = line.split(maxsplit=1)
                lines[i] = f"{int(max_solutions)}\t{parts[1]}"

        # Write the modified content to the new file
        with open(focmec_bash_path, 'w') as file:
            file.writelines(lines)

    def parse_solution_block(self, solution_text):
        """
        Parses a block of text containing Dip, Strike, Rake and other information
        and returns a dictionary with structured data.

        Parameters:
            solution_text (str): Text block containing solution information.

        Returns:
            dict: Parsed solution data.
        """
        parsed_data = {}

        # Patterns for parsing
        dip_strike_rake_pattern = r"Dip,Strike,Rake\s+([\d\.\-]+)\s+([\d\.\-]+)\s+([\d\.\-]+)"
        auxiliary_pattern = r"Dip,Strike,Rake\s+([\d\.\-]+)\s+([\d\.\-]+)\s+([\d\.\-]+)\s+Auxiliary Plane"
        lower_hem_pattern = r"Lower Hem\. Trend, Plunge of ([A-Z]),[N|T]\s+([\d\.\-]+)\s+([\d\.\-]+)\s+([\d\.\-]+)\s+([\d\.\-]+)"
        b_axis_pattern = r"B trend, B plunge, Angle:\s+([\d\.\-]+)\s+([\d\.\-]+)\s+([\d\.\-]+)"
        polarity_pattern = r"P Polarity error at\s+([A-Z]+)"
        weight_pattern = r"P Polarity weights:\s+([\d\.\-]+)"
        total_weight_pattern = r"Total P polarity weight is\s+([\d\.\-]+)"
        total_number_pattern = r"Total number:\s+(\d+)"

        # Main Plane
        main_match = re.search(dip_strike_rake_pattern, solution_text)
        if main_match:
            parsed_data['Main Plane'] = {
                'Dip': float(main_match.group(1)),
                'Strike': float(main_match.group(2)),
                'Rake': float(main_match.group(3)),
            }

        # Auxiliary Plane
        aux_match = re.search(auxiliary_pattern, solution_text)
        if aux_match:
            parsed_data['Auxiliary Plane'] = {
                'Dip': float(aux_match.group(1)),
                'Strike': float(aux_match.group(2)),
                'Rake': float(aux_match.group(3)),
            }

        # Lower Hemisphere Trends and Plunges
        for match in re.finditer(lower_hem_pattern, solution_text):
            plane_key = match.group(1)  # 'A' or 'P'
            parsed_data[f'{plane_key},T'] = {
                'Trend': float(match.group(2)),
                'Plunge': float(match.group(3)),
            }
            parsed_data[f'{plane_key},N'] = {
                'Trend': float(match.group(4)),
                'Plunge': float(match.group(5)),
            }

        # B Axis
        b_match = re.search(b_axis_pattern, solution_text)
        if b_match:
            parsed_data['B Axis'] = {
                'Trend': float(b_match.group(1)),
                'Plunge': float(b_match.group(2)),
                'Angle': float(b_match.group(3)),
            }

        # Polarity Error and Weights
        polarity_match = re.search(polarity_pattern, solution_text)
        if polarity_match:
            parsed_data['P Polarity Error'] = polarity_match.group(1)

        weight_match = re.search(weight_pattern, solution_text)
        if weight_match:
            parsed_data['P Polarity Weights'] = float(weight_match.group(1))

        total_weight_match = re.search(total_weight_pattern, solution_text)
        if total_weight_match:
            parsed_data['Total P Polarity Weight'] = float(total_weight_match.group(1))

        total_number_match = re.search(total_number_pattern, solution_text)
        if total_number_match:
            parsed_data['Total Number'] = int(total_number_match.group(1))

        return parsed_data


    @staticmethod
    def set_head(event_file):
        # "dd/mm/YYYY, HH:MM:SS.ffffff lon lat depth", as expected by extract_name
        with open(event_file) as f:
            for line in f:
                if line.startswith("GEOGRAPHIC"):
                    p = line.split()
                    return (f"{p[4]}/{p[3]}/{p[2]}, {p[5]}:{p[6]}:{float(p[7]):09.6f} "
                            f"{p[11]} {p[9]} {p[13]}")
        return "\n"

    # @staticmethod
    # def set_head(event_file):
    #     header = "\n"
    #     # helps to set a string in comments of focmec input
    #     try:
    #         origin: Origin = ObspyUtil.reads_hyp_to_origin(event_file)
    #         origin_time_formatted_string = origin.time.datetime.strftime("%d/%m/%Y, %H:%M:%S.%f")
    #
    #         lat = str(origin.longitude)
    #         lon = str(origin.latitude)
    #         depth = str(origin.depth / 1000)
    #         header = origin_time_formatted_string + " " + lat + " " + lon + " " + depth
    #     except:
    #         pass
    #     return header

    @staticmethod
    def extract_name(file_path):
        with open(file_path, 'r') as file:
            lines = file.readlines()

        for i, line in enumerate(lines):
            if "Input" in line:
                # Extract the line after "Input"
                epicenter_line = lines[i + 1].strip()
                # Split the line into date, time, and coordinates
                parts = epicenter_line.split(',')
                if len(parts) < 2:
                    continue  # Skip if line format is unexpected
                date = parts[0].strip()
                time_and_coordinates = parts[1].strip().split()
                time = time_and_coordinates[0]
                longitude = float(time_and_coordinates[1])
                latitude = float(time_and_coordinates[2])
                depth_km = float(time_and_coordinates[3])
                # Store data in a dictionary
                return {
                    "date": date,
                    "time": time,
                    "longitude": longitude,
                    "latitude": latitude,
                    "depth_km": depth_km}

        return None  # Return None if "Input" is not found

    @staticmethod
    def find_files(path_to_find):
        pattern = re.compile(r'.*lst$')  # Match files ending with ".grid0.loc.hyp"
        obsfiles = []  # Initialize the list
        for top_dir, _, files in os.walk(path_to_find):
            for file in files:
                # If the file matches the desired pattern, add it to the list
                if pattern.match(file):
                    obsfiles.append(os.path.join(top_dir, file))

        return obsfiles
    @staticmethod
    def extract_station_data(file_path):
        stations = []
        azimuths = []
        dips = []
        motions = []

        with open(file_path, 'r') as file:
            lines = file.readlines()

        # Find the start of the station data
        station_data_started = False
        for line in lines:
            # Skip lines until the header is detected
            if line.strip().startswith("Statn"):
                station_data_started = True
                continue

            # Skip processing lines until after header
            if not station_data_started:
                continue

            # Stop parsing if the data block ends
            if line.strip().startswith("Polarities/Errors:"):
                break

            # Process station data lines
            parts = line.split()
            if len(parts) < 4:
                continue  # Skip malformed lines

            try:
                # Extract fields
                station = parts[0]
                azimuth = float(parts[1])
                dip = float(parts[2])
                motion = parts[3]

                # Skip rows with '?' in motion
                if '?' in motion:
                    continue

                # Append to respective lists
                stations.append(station)
                azimuths.append(azimuth)
                dips.append(dip)
                motions.append(motion)

            except ValueError:
                # Ignore lines with invalid numeric values
                continue

        return stations, azimuths, dips, motions

    @staticmethod
    def find_loc_mec_file(loc_file):

        """
        Parameters
        ----------
        loc_file: Full path hyp file
        foc_mec_basedir: Full path focmec_output
        Returns
        -------

        """
        file_found = None
        origin: Origin = ObspyUtil.reads_hyp_to_origin(loc_file)
        time = origin.time.datetime.strftime("%d-%m-%Y_%H_%M_%S.%f")
        expected_foc_mec = time + ".lst"

        pattern = re.compile(r'.*lst$')  # Match files ending with ".grid0.loc.hyp"
        obsfiles = []  # Initialize the list

        foc_mec_basedir = os.path.dirname(loc_file)
        foc_mec_basedir = os.path.dirname(foc_mec_basedir)
        path_to_find = os.path.join(foc_mec_basedir, 'first_polarity/output')

        for top_dir, _, files in os.walk(path_to_find):
            for file in files:
                # If the file matches the desired pattern, add it to the list
                if pattern.match(file):
                    obsfiles.append(file)

        # obsfiles -->  list of lst files
        # expected_foc_mec --> expected file extracted from hyp file

        for file in obsfiles:
            if file == expected_foc_mec:
                file_found = file

        return file_found


    @staticmethod
    def drawFocMec(strike, dip, rake, sta, az, inc, pol, P_Trend, P_Plunge,
                                      T_Trend, T_Plunge, output_folder_file, plot_polarities=False, solution_collection = None):

        from obspy.imaging.beachball import beach
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib as mplt

        if platform.system() == 'Darwin':
            mplt.use("MacOSX")
        else:
            mplt.use("QtAgg")

        azims_pos = []
        incis_pos = []
        azims_neg = []
        incis_neg = []
        polarities = []
        bbox = dict(boxstyle="round, pad=0.2", fc="w", ec="k", lw=1.5, alpha=0.7)

        fig, ax = plt.subplots()
        fig.subplots_adjust(left=0.179, bottom=0.09, right=0.84, top=0.854, wspace=0.0, hspace=0.0)

        if solution_collection:
            for mech in solution_collection:
                strike_aux = mech["nodal_planes"].nodal_plane_1.strike
                dip_aux = mech["nodal_planes"].nodal_plane_1.dip
                rake_aux = mech["nodal_planes"].nodal_plane_1.rake
                beach_aux = beach([strike_aux, dip_aux, rake_aux], facecolor='b',
                                  edgecolor='0.3', linewidth=0.8, alpha=0.35, width=2, zorder=1)
                ax.add_collection(beach_aux)

        beach2 = beach([strike, dip, rake], facecolor='r', linewidth=1., alpha=0.75, width=2, zorder=2)
        ax.add_collection(beach2)

        ax.set_ylim(-1, 1)
        ax.set_xlim(-1, 1)

        if plot_polarities:
            N= len(sta)
            for j in range(N):
                station = sta[j]
                azim = az[j]
                inci = inc[j]
                polarity = str(pol[j])
                polarity = polarity[0]
                if inci > 90:
                    inci = 180. - inci
                    azim = -180. + azim
                plotazim = (np.pi / 2.) - ((azim / 180.) * np.pi)
                if polarity == "U":
                    azims_pos.append(plotazim)
                    incis_pos.append(inci)
                    x_pos = (inci * np.cos(plotazim))/90
                    y_pos = (inci * np.sin(plotazim))/90
                    polarities.append(polarity)
                    ax.text(x_pos, y_pos, "  " + station, va="top", bbox=bbox, zorder=3)
                if polarity == "D":
                    azims_neg.append(plotazim)
                    incis_neg.append(inci)
                    x_neg = (inci * np.cos(plotazim)) / 90
                    y_neg = (inci * np.sin(plotazim)) / 90
                    polarities.append(polarity)
                    ax.text(x_neg, y_neg, "  " + station, va="top", bbox=bbox, zorder=3)

            azims_pos = np.array(azims_pos)
            incis_pos = np.array(incis_pos)
            incis_pos=incis_pos/90
            x_pos=incis_pos*np.cos(azims_pos)
            y_pos=incis_pos*np.sin(azims_pos)
            #polarities = np.array(polarities, dtype=bool)
            ax.scatter(x_pos, y_pos, marker="o", lw=1, facecolor="b", edgecolor="k", s=50, zorder=4)

            azims_neg = np.array(azims_neg)
            incis_neg = np.array(incis_neg)
            incis_neg = incis_neg / 90
            x_neg = incis_neg * np.cos(azims_neg)
            y_neg = incis_neg * np.sin(azims_neg)
            ax.scatter(x_neg, y_neg, marker="o", lw=1, facecolor="w", edgecolor="k", s=50, zorder=4)

        #Let's plot P and T axes

        Paz = P_Trend
        Pinc = 90 - P_Plunge
        Taz = T_Trend
        Tinc = 90 - T_Plunge
        if Pinc > 90:
            Pinc = 180. - Pinc
            Paz = -180. + Paz
        Paz = (np.pi / 2.) - ((Paz / 180.) * np.pi)
        x_pos = (Pinc * np.cos(Paz)) / 90
        y_pos = (Pinc * np.sin(Paz)) / 90
        ax.scatter(x_pos, y_pos, marker="P", lw=1, facecolor="green", edgecolor="k", s=50, zorder=4)
        ax.text(x_pos, y_pos, "P-axis", va="top", bbox=bbox, zorder=3)

        if Tinc > 90:
            Tinc = 180. - Tinc
            Taz = -180. + Taz
        Taz = (np.pi / 2.) - ((Taz / 180.) * np.pi)
        x_pos = (Tinc * np.cos(Taz)) / 90
        y_pos = (Tinc * np.sin(Taz)) / 90
        ax.scatter(x_pos, y_pos, marker="X", lw=1, facecolor="green", edgecolor="k", s=50, zorder=4)
        ax.text(x_pos, y_pos, "T-axis", va="top", bbox=bbox, zorder=3)

        #mask = (polarities == True)
        #ax.set_title("Focal Mechanism")
        ax.set_axis_off()
        if output_folder_file:
            plt.savefig(output_folder_file)
        else:
            plt.show()


    @staticmethod
    def print_first_polarity_info(file_output_name, first_polarity_results):
        print("######")
        print("First Polarity Results: {Date},{time}".format(Date=file_output_name["date"],
                                                             time=file_output_name["time"]))
        print("Latitude {latitude}, Longitude {longitude}, Depth (km) {depth}".format(
            latitude=file_output_name["latitude"], longitude=file_output_name["longitude"],
            depth=file_output_name["depth_km"]))
        print("Strike: {Strike:.3f}".format(Strike=first_polarity_results["results"][0]))
        print("Dip: {Dip:.3f}".format(Dip=first_polarity_results["results"][1]))
        print("Rake: {Rake:.3f}".format(Rake=first_polarity_results["results"][2]))
        print("P axis trend & plunge: {Ptrend:.1f} {Pplunge:.1f}".format(
            Ptrend=first_polarity_results["results"][6],
            Pplunge=first_polarity_results["results"][7]
        ))
        print("T axis trend & plunge: {Ptrend:.1f} {Pplunge:.1f}".format(
            Ptrend=first_polarity_results["results"][8],
            Pplunge=first_polarity_results["results"][9]
        ))
        print("Misfit: {Misfit:.3f}".format(Misfit=first_polarity_results["results"][3]))
        print("GAP: {GAP:.3f}".format(GAP=first_polarity_results["results"][4]))
        print("Number of polarities: {NP:.0f}".format(NP=first_polarity_results["results"][5]))




