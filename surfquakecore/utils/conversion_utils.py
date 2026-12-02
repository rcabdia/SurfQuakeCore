import io
import os
import re
import numpy as np
import datetime
import pandas as pd
from obspy import UTCDateTime

# REAL writes the magnitude as -inf / -nan when the picks have no amplitude (e.g. PhaseNet or ccpick run
# without amplitudes); these names let eval() read those events back instead of silently dropping them
inf = float("inf")
nan = float("nan")


class EventLocation:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class PhaseLocation:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class ConversionUtils:

    @staticmethod
    def previewCatalog(realfile):
        with open(realfile, 'r') as f:
            data = f.read()
            f.close()

        data = data.split('[EventLocation')[1:]
        data_save = []
        catalog_preview = {}
        lats = []
        longs = []
        dates = []
        for i in np.arange(0, len(data)):
            data[i] = data[i].split('EventLocation')
            try:
                for j in np.arange(0, len(data[i])):
                    if j == len(data[i]) - 1:
                        data[i][j] = data[i][j][:-1]
                        data_save.append(eval('EventLocation' + data[i][j]))
                    else:
                        data_save.append(eval('EventLocation' + data[i][j])[0])
            except:
                pass

        for i in np.arange(0, len(data_save)):
            #print(data_save[i].date, data_save[i].lat, data_save[i].long, data_save[i].depth, data_save[i].var_magnitude)
            dates.append(data_save[i].date)
            lats.append(data_save[i].lat)
            longs.append(data_save[i].long)

        catalog_preview["date"] = dates
        catalog_preview["lats"] = lats
        catalog_preview["longs"] = longs

        return catalog_preview
    @staticmethod
    def _phase_key(phase):
        """'P', 'Pg', 'Pn' -> 'P'; 'S', 'Sg' -> 'S'."""
        phase = str(phase).strip()
        return phase[:1].upper() if phase else ""

    @staticmethod
    def read_pick_info(pick_files):
        """
        Read the original picks (channel and first motion) so that they can be attached to
        the picks associated by REAL, whose output only keeps network, station and phase.

        pick_files: one path or a list of paths. Accepted formats:
          - pick files in NonLinLoc format (nll_picks.txt, output of 'surfquake polarity', ...)
          - original_picks.csv written by the pickers (columns station, phase, date_time, channel)
        Files that cannot be read are skipped.

        Returns {(station, 'P' or 'S'): [(UTCDateTime, component, first_motion), ...]}
        """
        info = {}
        if not pick_files:
            return info
        if isinstance(pick_files, str):
            pick_files = [pick_files]
        for pick_file in pick_files:
            if not os.path.isfile(pick_file):
                continue
            try:
                if pick_file.lower().endswith(".csv"):
                    ConversionUtils._add_csv_picks(info, pd.read_csv(pick_file))
                else:
                    df = pd.read_csv(io.StringIO(ConversionUtils._clean_pick_text(pick_file)), sep=r"\s+")
                    if "Hourmin" in df.columns and "Hour_min" not in df.columns:
                        df = df.rename(columns={"Hourmin": "Hour_min"})
                    ConversionUtils._add_nll_picks(info, df)
            except Exception:
                continue  # not a pick file
        return info

    @staticmethod
    def _clean_pick_text(pick_file):
        """
        Text of a NonLinLoc-style pick file as one table: removes the 'Event_X' lines and blank lines
        between events (nll_input.txt of REAL, output of the coincidence trigger) and the header
        repeated in every event, keeping only the first header.
        """
        lines, header = [], None
        with open(pick_file, "r") as f:
            for line in f:
                text = line.strip()
                if not text or re.match(r"^event", text, flags=re.IGNORECASE):
                    continue
                if text.startswith("Station_name"):
                    if header is None:
                        header = line
                        lines.append(line)
                    continue
                lines.append(line)
        return "".join(lines)

    @staticmethod
    def _add_nll_picks(info, df):
        df = df[["Station_name", "Component", "P_phase_descriptor", "First_Motion",
                 "Date", "Hour_min", "Seconds"]]
        for _, row in df.iterrows():
            key = (str(row["Station_name"]).strip(), ConversionUtils._phase_key(row["P_phase_descriptor"]))
            hh, mm = divmod(int(row["Hour_min"]), 100)
            t = UTCDateTime(str(int(row["Date"]))) + hh * 3600 + mm * 60 + float(row["Seconds"])
            info.setdefault(key, []).append((t, str(row["Component"]).strip(), str(row["First_Motion"]).strip()))

    @staticmethod
    def _add_csv_picks(info, df):
        df = df[["station", "phase", "date_time", "channel"]]
        for _, row in df.iterrows():
            key = (str(row["station"]).strip(), ConversionUtils._phase_key(row["phase"]))
            info.setdefault(key, []).append((UTCDateTime(str(row["date_time"])), str(row["channel"]).strip(), "?"))

    @staticmethod
    def match_pick(info, station, phase, t_pick, tol=0.05, component="Z"):
        """
        Find the original pick of a REAL phase: same station, same phase type, time within tol.
        Returns (component, first_motion), with '?' where nothing is known. The first motion is
        only taken for P phases on the vertical channel (component).
        """
        candidates = [c for c in info.get((station, ConversionUtils._phase_key(phase)), [])
                      if abs(c[0] - t_pick) <= tol]
        if not candidates:
            return "?", "?"
        candidates.sort(key=lambda c: abs(c[0] - t_pick))
        comp = next((c[1] for c in candidates if c[1] not in ("", "?", "nan")), "?")
        fm = "?"
        if ConversionUtils._phase_key(phase) == "P":
            fm = next((c[2] for c in candidates if c[2] in ("U", "D") and c[1].endswith(component)), "?")
        return comp, fm

    @staticmethod
    def read_polarities(polarity_files, component="Z"):
        """
        Read the first-motion polarities of pick files in NonLinLoc format
        (for example, the output of 'surfquake polarity').
        Returns {station: [(UTCDateTime, 'U' or 'D'), ...]} with the P picks of the
        vertical channels that have a polarity.
        """
        polarities = {}
        for (sta, phase), picks in ConversionUtils.read_pick_info(polarity_files).items():
            if phase != "P":
                continue
            for t, comp, fm in picks:
                if fm in ("U", "D") and comp.endswith(component):
                    polarities.setdefault(sta, []).append((t, fm))
        return polarities

    @staticmethod
    def _real_run_day(event):
        """
        Day REAL was run for (its -D option): the event origin date-time minus its origin time in
        seconds of that day. The absolute times of the phases are counted from this day.
        """
        t0 = event.date - datetime.timedelta(seconds=event.origin_time)
        t0 = t0 + datetime.timedelta(hours=12)  # robust against rounding of the origin time
        return datetime.datetime(t0.year, t0.month, t0.day)

    @staticmethod
    def real2nll(realfile, nllfile, polarity_files=None, tol=0.05):
        """
        Convert the REAL output into a NonLinLoc pick file (one block per event).
        REAL does not keep the channel of the picks, so the original pick files
        (polarity_files: nll_picks.txt, original_picks.csv, output of 'surfquake polarity'...)
        are searched for each associated pick (same station, same phase, time within tol seconds)
        to recover its Component and, for P picks on the vertical channel, its First_Motion (U/D).
        """
        pick_info = ConversionUtils.read_pick_info(polarity_files)
        n_pol = sum(1 for picks in pick_info.values() for p in picks if p[2] in ("U", "D"))
        if n_pol > 0:
            print(f"[INFO] {n_pol} P-wave polarities read from the pick files")
        n_found = n_total = 0
        with open(realfile, 'r') as f:
            data = f.read()
            f.close()

        data_save = []
        data = data.split('[EventLocation')[1:]

        for i in np.arange(0, len(data)):
            data[i] = data[i].split('EventLocation')
            try:
                for j in np.arange(0, len(data[i])):
                    if j == len(data[i]) - 1:
                        data[i][j] = data[i][j][:-1]
                        data_save.append(eval('EventLocation' + data[i][j]))
                    else:
                        data_save.append(eval('EventLocation' + data[i][j])[0])
            except:
                pass

        with open(nllfile, 'w') as g:
            for i in np.arange(0, len(data_save)):
                # Event_X line before every event, as in the output of the coincidence trigger
                g.write(f"Event_{i + 1}\n")
                g.write("Station_name\tInstrument\tComponent\tP_phase_onset\tP_phase_descriptor\tFirst_Motion\tDate\t"
                        "Hourmin\t""Seconds\tGAU\tErr\tCoda_duration\tAmplitude\tPeriod\n")

                for j in np.arange(0, len(data_save[i].phases)):

                    if data_save[i].phases[j].weight > 0.95:
                        weight = 2.00E-02
                    elif 0.95 >= data_save[i].phases[j].weight > 0.9:
                        weight = 4.00E-02
                    elif 0.9 >= data_save[i].phases[j].weight > 0.8:
                        weight = 7.00E-02
                    elif 0.8 >= data_save[i].phases[j].weight > 0.7:
                        weight = 1.50E-01
                    elif 0.7 >= data_save[i].phases[j].weight > 0.6:
                        weight = 1.00E-01
                    else:
                        weight = 5.00E-01

                    # Pick time: absolute_travel_time is in seconds from the start of the day REAL was run
                    # for (it can be > 86400 or the event origin can be on the previous day), so the full
                    # date-time is built from that day, rounded to ms so that 59.9996 s is never written as 60.000
                    run_day = ConversionUtils._real_run_day(data_save[i])
                    t_pick = UTCDateTime(run_day) + data_save[i].phases[j].absolute_travel_time
                    t_pick = UTCDateTime(round(t_pick.timestamp, 3))
                    date_str = t_pick.strftime("%Y%m%d")
                    hour = f'{t_pick.hour:02}'
                    minute = f'{t_pick.minute:02}'
                    seconds = t_pick.second + t_pick.microsecond / 1e6

                    # Component and first motion from the original picks: same station, phase, time within tol
                    comp, fm = ConversionUtils.match_pick(pick_info, data_save[i].phases[j].station,
                                                          data_save[i].phases[j].phase_name, t_pick, tol=tol)
                    n_total += 1
                    if comp != "?":
                        n_found += 1

                    g.write(f"{data_save[i].phases[j].station}\t?\t{comp}\t?\t{data_save[i].phases[j].phase_name}\t{fm}\t"
                            f"{date_str}\t"
                            f"{hour + minute}\t"
                            f"{seconds:06.3f}\t"
                            f"GAU\t{weight:.2E}\t"
                            f"-1.00E+00\t{data_save[i].phases[j].phase_amplitude}\t-1.00E+00\n")

                g.write("\n")

        if n_total > 0 and n_found < n_total:
            print(f"[WARNING] Channel not found in the pick files for {n_total - n_found} of {n_total} "
                  f"associated picks; Component written as '?'")