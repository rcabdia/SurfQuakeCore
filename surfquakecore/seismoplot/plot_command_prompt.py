#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
plot_command_prompt.py
"""

import os
import readline
import atexit
import shlex
from obspy import UTCDateTime
from typing import Optional
from surfquakecore.data_processing.processing_methods import filter_trace, print_surfquake_trace_headers

# Spectral estimators accepted by 'spectrum' and 'save_tf spectrum'
SPECTRUM_MODES = ("fft", "multitaper", "burg", "yule", "covar", "modcovar", "minvar", "music", "ev")
PARAMETRIC_MODES = ("burg", "yule", "covar", "modcovar", "minvar", "music", "ev")
PSEUDO_MODES = ("music", "ev")  # need --nsig, pseudo-spectrum (no physical units)


class PlotCommandPrompt:
    def __init__(self, plot_proj):
        self.plot_proj = plot_proj
        self.prompt_active = False
        histfile = os.path.expanduser("~/.plot_command_history")

        try:
            # Limit history file size before loading
            readline.set_history_length(200)
            if os.path.exists(histfile):
                # Check file size - if suspiciously large, truncate it first
                size = os.path.getsize(histfile)
                if size > 50_000:  # > 50KB is abnormal for a command history
                    print(f"[WARN] History file is large ({size} bytes), truncating...")
                    open(histfile, 'w').close()  # truncate
                else:
                    readline.read_history_file(histfile)
        except (FileNotFoundError, OSError):
            pass

        atexit.register(readline.write_history_file, histfile)
        self.commands = {
            "n": self._cmd_next,
            "b": self._cmd_prev,
            "filter": self._cmd_filter,
            "rmean": self._cmd_rmean,
            "flip": self._cmd_flip,
            "reverse": self._cmd_reverse,
            "back2future": self._cmd_back2future,
            "b2f": self._cmd_back2future,
            "taper": self._cmd_taper,
            "normalize": self._cmd_normalize,
            "norm": self._cmd_normalize,
            "remove_spikes": self._cmd_remove_spikes,
            "wiener": self._cmd_wiener,
            "rq": self._cmd_rq,
            "spectrogram": self._cmd_spectrogram,
            "spec": self._cmd_spectrogram,
            "spectrum": self._cmd_spectrum,
            "sp": self._cmd_spectrum,
            "cwt": self._cmd_cwt,
            "coh": self._cmd_coherence,
            "tf": self._cmd_coherence,
            "pm": self._cmd_pm,
            "p": self._cmd_pick,
            "beam": self._cmd_beam,
            "smap": self._cmd_smap,
            "stack": self._cmd_stack,
            "xcorr": self._cmd_xcorr,
            "conv": self._cmd_conv,
            "deconv": self._cmd_deconv,
            "deconvolve": self._cmd_deconv,
            "plot_type": self._cmd_type,
            "cut": self._cmd_cut,
            "rotate": self._cmd_rotate,
            "concat": self._cmd_concat,
            "algebra": self._apply_algebra,
            "load_picks": self._cmd_load_picks,
            "shift": self._cmd_shift,
            "write": self._cmd_write,
            "save_tf": self._cmd_save_tf,
            "info": self.plot_command_prompt,
            "runpy": self._cmd_post_script,
            "macro": self._cmd_macro,
            "pause": self._cmd_pause,
            "denoise": self._cmd_denoise,
            "denoise_dwt": self._cmd_denoise,
            "diff": self._cmd_diff,
            "differentiate": self._cmd_diff,
            "int": self._cmd_int,
            "integrate": self._cmd_int,
            "remove_response": self._cmd_remove_response,
            "synch": self._cmd_synch,
            "show_mode": self._cmd_show_mode,
            "batch": self._cmd_macro,
            "help": self._cmd_help,
            "exit": self._cmd_exit,
            "history": self._cmd_history,
        }

    def make_abs(self, path: Optional[str]) -> Optional[str]:
        return os.path.abspath(path) if path else None

    def _cmd_history(self, args):
        """
        Show the last N meaningful commands entered (default 10).
        Single-character navigation keys (n, p, c, e, etc.) and
        'help'/'exit' commands are skipped.

        Usage:
            history [N]
        Example:
            >> history
            >> history 20
        """
        n = 10
        if len(args) > 1:
            try:
                n = int(args[1])
            except ValueError:
                print("[ERROR] N must be an integer.")
                return

        excluded_keywords = ("help", "exit", "history", "clear")

        total = readline.get_current_history_length()

        filtered = []
        for i in range(total, 0, -1):
            cmd = readline.get_history_item(i)
            if not cmd:
                continue
            stripped = cmd.strip()
            if len(stripped) <= 1:
                continue
            if any(kw in stripped.lower() for kw in excluded_keywords):
                continue
            filtered.append(cmd)
            if len(filtered) >= n:
                break

        for idx, cmd in enumerate(reversed(filtered), start=1):
            print(f"{idx}: {cmd}")

    def _cmd_exit(self, args):

        import warnings
        warnings.filterwarnings("ignore", message="resource_tracker: There appear to be")

        #     """
        #     Exit the plot and close the interactive session.
        #     Usage: exit
        #     """

        import matplotlib.pyplot as plt
        import gc
        import multiprocessing as mp
        import warnings

        print("[INFO] Exiting interactive plotting session.")
        self.prompt_active = False
        self._exit_code = "exit"
        #
        try:
            if self.plot_proj and hasattr(self.plot_proj, "fig"):
                plt.close(self.plot_proj.fig)
                self.plot_proj.fig = None
        except Exception:
            pass

        # Explicitly call garbage collector to release mpl backends/semaphores
        gc.collect()

        # On macOS, also consider forcibly terminating child processes if you're using any (e.g., in FK)
        try:
            mp.active_children()
            mp.get_context().get_logger().setLevel("ERROR")  # suppress log noise
        except Exception:
            pass

        # Suppress final cleanup warning from multiprocessing
        warnings.filterwarnings("ignore", message="resource_tracker: There appear to be")

        print("[INFO] Cleanup complete.")

    def run(self) -> str:
        """
        Run the interactive command prompt loop.

        Returns
        -------
        str
            A string exit code:
            - 'next': User typed 'n' to continue
            - 'pick': User wants to return to picking mode
        """

        if self.prompt_active:
            return "next"  # Prevent re-entry

        self.prompt_active = True
        self._exit_code = "next"  # Default: move to next plot

        while self.prompt_active:
            try:
                cmd_line = input(">> ").strip()
                if not cmd_line:
                    continue

                parts = self._parse_line(cmd_line)
                if not parts:
                    continue
                cmd = parts[0].lower()

                handler = self.commands.get(cmd)
                if handler:
                    handler(parts)
                else:
                    print(f"[WARN] Unknown command: {cmd}")
            except Exception as e:
                print(f"[ERROR] Command failed: {e}")

        return self._exit_code

    @staticmethod
    def _parse_line(line, comments=False):
        """
        Split a command line. shlex keeps quoted values together, e.g.
        cut --start "2023-01-01 12:00:00" --end "2023-01-01 12:01:00".
        comments=True: '#' starts a comment (macro files).
        """
        try:
            return shlex.split(line, comments=comments)
        except ValueError:  # unbalanced quotes -> plain split
            if comments:
                line = line.split("#", 1)[0]
            return line.split()

    # ==================================================================
    #  PIPELINE STEPS IN THE PROMPT (same code and parameters as the
    #  processing config): denoise, diff, int, remove_response, synch
    # ==================================================================
    @staticmethod
    def _options(args, spec, usage):
        """
        Parse '--key value' options. spec: {key: (type, default)}. A value may be
        given as 'a,b,c' or as several tokens (for lists). Returns dict or None.
        """
        values = {k: d for k, (_, d) in spec.items()}
        i = 1
        while i < len(args):
            opt = args[i]
            if not opt.startswith("--") or opt[2:] not in spec:
                print(f"[ERROR] Unknown option '{opt}'. {usage}")
                return None
            key = opt[2:]
            conv = spec[key][0]
            vals = []
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                vals += [v for v in args[i].split(",") if v]
                i += 1
            if not vals:
                print(f"[ERROR] Missing value for --{key}. {usage}")
                return None
            try:
                values[key] = [conv(v) for v in vals] if conv is list else conv(vals[0]) \
                    if len(vals) == 1 else [conv(v) for v in vals]
            except ValueError:
                print(f"[ERROR] Invalid value for --{key}: {' '.join(vals)}. {usage}")
                return None
        return values

    def _apply_trace_step(self, step, label):
        """Run one pipeline trace step (seismogram_analysis) on every loaded trace."""
        from surfquakecore.data_processing.seismogram_analysis import SeismogramData

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return
        inventory = getattr(self.plot_proj, "inventory", None)
        new, done = [], 0
        for tr in traces:
            try:
                out = SeismogramData.run_analysis(tr.copy(), [step], inventory=inventory)
            except Exception as e:
                print(f"[ERROR] {tr.id}: {e}")
                out = None
            if out is None or out.stats.npts == 0:
                print(f"[ERROR] {label} failed for {tr.id}: trace left unchanged.")
                new.append(tr)
            else:
                new.append(out)
                done += 1
        print(f"[INFO] {label} applied to {done}/{len(traces)} traces.")
        if done == 0:
            return
        self.plot_proj.trace_list = new
        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_denoise(self, args):
        """
        Wavelet (DWT) denoising: soft-threshold of the detail coefficients of
        every level (same as the processing step wavelet_denoise).

        Usage:
            denoise [--wavelet <name>] [--threshold <t>]
                --wavelet    db2..db20, sym2..sym8, coif..., default sym4
                --threshold  relative to the largest coefficient of each level, default 0.04
        Example:
            >> denoise
            >> denoise --wavelet db6 --threshold 0.1
        """
        from surfquakecore.data_processing.validators.constants import WAVELET_METHODS

        usage = "Usage: denoise [--wavelet <name>] [--threshold <t>]"
        o = self._options(args, {"wavelet": (str, "sym4"), "threshold": (float, 0.04)}, usage)
        if o is None:
            return
        if o["wavelet"] not in WAVELET_METHODS:
            print(f"[ERROR] Wavelet '{o['wavelet']}' not supported. Use one of: {', '.join(WAVELET_METHODS)}")
            return
        if not 0 < o["threshold"] < 1:
            print("[ERROR] --threshold must be between 0 and 1.")
            return
        self._apply_trace_step({"name": "wavelet_denoise", "dwt": o["wavelet"], "threshold": o["threshold"]},
                               f"denoise ({o['wavelet']}, threshold {o['threshold']:g})")

    def _cmd_diff(self, args):
        """
        Differentiate the traces (e.g. displacement -> velocity).

        Usage:
            diff [--method gradient|spectral]     (default gradient)
        Example:
            >> diff
            >> diff --method spectral
        """
        usage = "Usage: diff [--method gradient|spectral]"
        o = self._options(args, {"method": (str, "gradient")}, usage)
        if o is None:
            return
        if o["method"] not in ("gradient", "spectral"):
            print(f"[ERROR] {usage}")
            return
        self._apply_trace_step({"name": "differentiate", "method": o["method"]}, f"diff ({o['method']})")

    def _cmd_int(self, args):
        """
        Integrate the traces (e.g. velocity -> displacement).

        Usage:
            int [--method cumtrapz|spline|spectral]     (default cumtrapz)
        Example:
            >> int
            >> int --method spectral
        """
        from surfquakecore.data_processing.validators.constants import INTEGRATE_METHODS

        usage = f"Usage: int [--method {'|'.join(INTEGRATE_METHODS)}]"
        o = self._options(args, {"method": (str, "cumtrapz")}, usage)
        if o is None:
            return
        if o["method"] not in INTEGRATE_METHODS:
            print(f"[ERROR] {usage}")
            return
        self._apply_trace_step({"name": "integrate", "method": o["method"]}, f"int ({o['method']})")

    def _cmd_remove_response(self, args):
        """
        Remove the instrument response with the loaded inventory (-i), or
        simulate a Wood-Anderson seismograph.

        Usage:
            remove_response [--units DISP|VEL|ACC|WA] [--pre_filt f1 f2 f3 f4] [--water_level <dB>]
                --units        default VEL (WA = Wood Anderson)
                --pre_filt     4 corner frequencies in Hz (a,b,c,d), default none
                --water_level  default 60
        Example:
            >> remove_response --units DISP --pre_filt 0.05 0.1 20 25
        """
        usage = "Usage: remove_response [--units DISP|VEL|ACC|WA] [--pre_filt f1 f2 f3 f4] [--water_level <dB>]"
        if getattr(self.plot_proj, "inventory", None) is None:
            print("[ERROR] No inventory loaded: start the plot with the metadata (-i / --inventory).")
            return
        o = self._options(args, {"units": (str, "VEL"), "pre_filt": (float, None),
                                 "water_level": (float, 60.0)}, usage)
        if o is None:
            return
        units = o["units"].upper()
        units = {"WA": "Wood Anderson", "WOOD_ANDERSON": "Wood Anderson"}.get(units, units)
        if units not in ("DISP", "VEL", "ACC", "Wood Anderson"):
            print(f"[ERROR] {usage}")
            return
        pre_filt = o["pre_filt"]
        if pre_filt is not None:
            if not isinstance(pre_filt, list) or len(pre_filt) != 4 or sorted(pre_filt) != pre_filt:
                print("[ERROR] --pre_filt needs 4 increasing frequencies, e.g. 0.05 0.1 20 25")
                return
        self._apply_trace_step({"name": "remove_response", "units": units, "pre_filt": pre_filt,
                                "water_level": o["water_level"]},
                               f"remove_response ({units})")

    def _cmd_synch(self, args):
        """
        Synchronise the traces (same as the processing step synch).

        Usage:
            synch [mccc|starttime]     (default mccc)
                mccc       multichannel cross-correlation: aligns the waveforms
                           (no picks needed; same sampling rate required)
                starttime  every trace starts at the same reference time
        Picks keep their absolute times (the pick file stays valid); they are not
        drawn on traces moved away from them. 'b2f' undoes it.
        Example:
            >> cut
            >> synch
        """
        from obspy import Stream
        from surfquakecore.data_processing.seismogram_analysis import StreamProcessing

        usage = "Usage: synch [mccc|starttime]"
        if len(args) > 2:
            print(f"[ERROR] {usage}")
            return
        method = {"mccc": "MCCC", "starttime": "starttime"}.get(args[1].lower() if len(args) > 1 else "mccc")
        if method is None:
            print(f"[ERROR] {usage}")
            return
        traces = getattr(self.plot_proj, "trace_list", [])
        if len(traces) < 2:
            print("[WARN] synch needs at least two traces.")
            return
        if method == "MCCC" and len({round(tr.stats.sampling_rate, 6) for tr in traces}) > 1:
            print("[ERROR] MCCC needs the same sampling rate in every trace (use resampled data).")
            return
        try:
            sp = StreamProcessing(Stream([tr.copy() for tr in traces]), [{"name": "synch", "method": method}],
                                  getattr(self.plot_proj, "inventory", None))
            out = sp.run_stream_processing()
        except Exception as e:
            print(f"[ERROR] synch failed: {e}")
            return
        if out is None or len(out) == 0:
            print("[ERROR] synch returned no traces.")
            return
        print(f"[INFO] synch ({method}) applied to {len(out)} traces.")
        self.plot_proj.trace_list = list(out)
        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_pause(self, args):
        """
        Pause, e.g. inside a macro to watch every step. The plot is redrawn
        first if the traces changed (also when show_mode is off).

        Usage:
            pause            wait until Enter is pressed
            pause <seconds>  wait that many seconds
        Example (macro file):
            filter bandpass 1 10
            pause 2
            denoise
            pause
        """
        import time
        import matplotlib.pyplot as plt

        seconds = None
        if len(args) > 1:
            try:
                seconds = float(args[1])
            except ValueError:
                print("[ERROR] Usage: pause [seconds]")
                return
            if seconds < 0:
                print("[ERROR] Seconds must be >= 0.")
                return
        proj = self.plot_proj
        if getattr(proj, "_redraw_pending", False):  # show the current traces first
            proj._redraw_pending = False
            refresh = getattr(proj, "_refresh_from_prompt", None)
            if refresh is not None:
                refresh(force=True)
                proj._redraw_pending = False
        if seconds is None:
            try:
                input("[PAUSE] Press Enter to continue...")
            except EOFError:
                pass
            return
        print(f"[PAUSE] {seconds:g} s")
        if getattr(proj, "fig", None) is not None and plt.fignum_exists(proj.fig.number):
            plt.pause(seconds)  # keeps the plot window alive while waiting
        else:
            time.sleep(seconds)

    def _cmd_show_mode(self, args):
        """
        Redraw the plot after every command that changes the traces (on, default),
        or not (off): useful to run many commands quickly and look at the result
        once. Macros switch it off while they run.

        Usage:
            show_mode            # show the current value
            show_mode on|off     # also true/false, 1/0, yes/no
        """
        proj = self.plot_proj
        if len(args) == 1:
            state = "on" if getattr(proj, "show_mode", True) else "off"
            pending = " (redraw pending)" if getattr(proj, "_redraw_pending", False) else ""
            print(f"[INFO] show_mode is {state}{pending}.")
            return
        value = args[1].lower()
        if value in ("on", "true", "1", "yes"):
            on = True
        elif value in ("off", "false", "0", "no"):
            on = False
        else:
            print("[ERROR] Usage: show_mode [on|off]")
            return
        redraw = proj.set_show_mode(on)
        print(f"[INFO] show_mode {'on' if on else 'off'}"
              + ("." if on else ": the plot is not redrawn until 'show_mode on' or 'p'."))
        if redraw:  # traces changed while it was off: show them now
            self.prompt_active = False
            self._exit_code = "replot"

    MAX_MACRO_DEPTH = 5

    def _cmd_macro(self, args):
        """
        Run the commands written in a text file, one per line, one after another,
        as if they were typed at the prompt.

        Usage:
            macro <file> [--keep-going]
            batch <file> [--keep-going]

        File:
            # comments start with '#', empty lines are ignored
            rmean
            taper --max_percentage 0.05
            filter bandpass 1 10 --corners 4
            cut --start "2021-01-26 21:43:30" --end "2021-01-26 21:44:30"

        After a command that changes the traces (filter, cut, rotate, n/b...) the
        plot is redrawn before the next command, so every command sees the
        current traces. 'p' (picking mode) or 'exit' in the file stop the macro.
        An unknown or failing command stops the macro, unless --keep-going.
        A macro can call another macro (up to 5 levels, never itself).
        """
        usage = "Usage: macro <file> [--keep-going]"
        rest = [a for a in args[1:] if a != "--keep-going"]
        keep_going = len(rest) != len(args) - 1
        if len(rest) != 1:
            print(f"[ERROR] {usage}")
            return

        path = os.path.abspath(os.path.expanduser(rest[0]))
        if not os.path.isfile(path):
            print(f"[ERROR] Macro file not found: {path}")
            return

        stack = getattr(self, "_macro_stack", [])
        if path in stack:
            print(f"[ERROR] Macro {os.path.basename(path)} calls itself — not run.")
            return
        if len(stack) >= self.MAX_MACRO_DEPTH:
            print(f"[ERROR] Too many nested macros (max {self.MAX_MACRO_DEPTH}) — not run.")
            return

        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw_lines = f.read().splitlines()
        except OSError as e:
            print(f"[ERROR] Could not read macro file: {e}")
            return

        steps = []  # (line number, text, parts)
        for n, line in enumerate(raw_lines, start=1):
            parts = self._parse_line(line, comments=True)
            if parts:
                steps.append((n, line.strip(), parts))
        if not steps:
            print(f"[WARN] Macro {os.path.basename(path)} has no commands.")
            return

        name = os.path.basename(path)
        total = len(steps)
        print(f"[INFO] Macro {name}: {total} command(s)" + (" (keep going on errors)" if keep_going else ""))

        stack.append(path)
        self._macro_stack = stack
        previous_show = getattr(self.plot_proj, "show_mode", True)
        if previous_show:
            print("[INFO] show_mode off while the macro runs (the plot is redrawn at the end).")
        self.plot_proj.show_mode = False
        done = 0
        try:
            for i, (n, text, parts) in enumerate(steps, start=1):
                print(f">> [{name} {i}/{total}] {text}")
                cmd = parts[0].lower()
                handler = self.commands.get(cmd)
                if handler is None:
                    print(f"[ERROR] {name} line {n}: unknown command '{cmd}'.")
                    if keep_going:
                        continue
                    print(f"[INFO] Macro stopped ({done}/{total} commands run).")
                    return
                try:
                    handler(parts)
                except Exception as e:
                    print(f"[ERROR] {name} line {n}: '{text}' failed: {e}")
                    if not keep_going:
                        print(f"[INFO] Macro stopped ({done}/{total} commands run).")
                        return
                    continue
                done += 1

                if self.prompt_active:
                    continue
                if self._exit_code == "replot":
                    if i < total:
                        # traces changed: redraw now, so the next command works on them
                        refresh = getattr(self.plot_proj, "_refresh_from_prompt", None)
                        if refresh is not None:
                            refresh()
                        self.prompt_active = True
                        self._exit_code = "next"
                    # last command: the prompt redraws as usual
                    continue
                # 'p', 'exit'...: the prompt ends here
                if i < total:
                    print(f"[INFO] Macro stopped by '{cmd}': {total - i} command(s) not run.")
                return
            print(f"[INFO] Macro {name} finished: {done}/{total} commands run.")
        finally:
            stack.pop()
            redraw = self.plot_proj.set_show_mode(previous_show)
            # prompt goes on: redraw now. (If the macro ended with a processing
            # command or 'p', the prompt redraws when it returns.)
            if redraw and self.prompt_active:
                refresh = getattr(self.plot_proj, "_refresh_from_prompt", None)
                if refresh is not None and refresh():
                    print("[INFO] Plot updated.")

    def _cmd_pick(self, args):
        print("[INFO] Returning to picking mode...")
        self.prompt_active = False
        self._exit_code = "p"

    def _cmd_next(self, args):
        print("[INFO] Advancing to next subplot set...")
        self.plot_proj.current_page += 1
        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_load_picks(self, args):

        """
        Load picks from an ISP/CSV-like table (with headers) and draw them.
        Usage:
            load_picks --file <path> [--delim <regex_or_char>]
                       [--start <time>] [--end <time>] [--all]
        Only picks inside the loaded traces' time span are loaded (narrowed by
        --start / --end); --all: no limit. The rest is kept in the file.
        """
        path = None
        delim = r"\s+"
        start = end = None
        use_traces = True

        it = iter(args[1:])
        for arg in it:
            if arg == "--file":
                try:
                    path = os.path.abspath(next(it))
                except StopIteration:
                    print("[ERROR] Missing value after --file")
                    return
            elif arg == "--delim":
                try:
                    delim = next(it)
                except StopIteration:
                    print("[ERROR] Missing value after --delim")
                    return
            elif arg in ("--start", "--end"):
                try:
                    value = UTCDateTime(next(it))
                except StopIteration:
                    print(f"[ERROR] Missing value after {arg}")
                    return
                except Exception:
                    print(f"[ERROR] Invalid time after {arg} (e.g. 2024-01-03T10:00:00)")
                    return
                if arg == "--start":
                    start = value
                else:
                    end = value
            elif arg == "--all":
                use_traces = False

        if not path:
            print("[ERROR] Use: load_picks --file <path> [--delim <regex_or_char>] "
                  "[--start <time>] [--end <time>] [--all]")
            return
        if start is not None and end is not None and end <= start:
            print("[ERROR] --end must be after --start")
            return
        if not os.path.exists(path):
            print(f"[ERROR] File not found: {path}")
            return

        try:
            self.plot_proj.import_nlloc_obs(path, delimiter=delim, start=start, end=end,
                                            use_traces=use_traces)
            if getattr(self.plot_proj, "fig", None):
                self.plot_proj._redraw_picks()
                self.plot_proj._update_info_box()
                self.plot_proj.fig.canvas.draw_idle()

                print("[INFO] Returning to picking mode...")
                self.prompt_active = False
                self._exit_code = "p"
        except Exception as e:
            print(f"[ERROR] Failed to load ISP picks: {e}")

    def plot_command_prompt(self, args):

        traces = getattr(self.plot_proj, "trace_list", [])

        try:
            print_surfquake_trace_headers(traces, max_columns=3)
        except Exception as e:
            print(f"Error displaying info: {e}")

    def _cmd_rq(self, args):
        """
        Remove the seismic Q factor (SAC RQ): the amplitude spectrum is multiplied by
        exp(pi * R * f / (Q * C)), the phase is kept.

        Usage:
            rq [--q <Q>] [--r <km>|header] [--c <km/s>] [--eta <e>] [--fref <Hz>]
               [--fmax <Hz>] [--max_gain <g>]
        Example:
            >> rq --q 200 --r header --c 3.5 --fmax 15
        """
        import warnings
        from surfquakecore.data_processing.processing_methods import remove_q

        params = {"q": 1.0, "r": 0.0, "c": 1.0, "eta": 0.0, "fref": 1.0,
                  "fmax": None, "max_gain": None}

        it = iter(args[1:])
        opt = None
        try:
            for opt in it:
                key = opt.lstrip("-").lower()
                if key not in params:
                    print(f"[ERROR] Unknown option: {opt}. Type 'help rq'.")
                    return
                value = next(it)
                if key == "r" and value.lower() == "header":
                    params["r"] = "header"
                else:
                    params[key] = float(value)
        except StopIteration:
            print(f"[ERROR] Missing value for {opt}.")
            return
        except ValueError:
            print(f"[ERROR] Invalid value for {opt}.")
            return

        if params["r"] == 0.0:
            print("[WARN] R = 0 km: the correction does nothing. Use --r <km> or --r header.")
            return

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return

        done = 0
        for tr in traces:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    remove_q(tr, inplace=True, **params)
                for w in caught:
                    print(f"[WARN] {tr.id}: {w.message}")
                # keep the trace header clean (it may be written later to HDF5)
                info = tr.stats.pop("remove_q", {})
                print(f"[INFO] {tr.id}: R={info.get('r'):.2f} km, "
                      f"max gain={info.get('max_gain_applied', 1.0):.3g}")
                done += 1
            except Exception as e:
                print(f"[ERROR] rq failed for {tr.id}: {e} (trace left unchanged)")

        print(f"[INFO] rq (Q={params['q']}, C={params['c']} km/s, eta={params['eta']}, "
              f"fmax={params['fmax']}, max_gain={params['max_gain']}) "
              f"applied to {done}/{len(traces)} traces.")
        if done == 0:
            return

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_remove_spikes(self, args):
        """
        Remove spikes from the traces with the Hampel filter (median / MAD).

        Usage:
            remove_spikes [--window <sec>] [--sigma <float>]
        Example:
            >> remove_spikes
            >> remove_spikes --window 2 --sigma 6
        """
        try:
            from surfquakecore.cython_module.hampel import hampel
        except ImportError:
            print("[ERROR] Hampel no compiled. Install gcc compiler and reinstall surfquake")
            return

        window = 1.0  # seconds
        sigma = 5.0

        it = iter(args[1:])
        opt = None
        try:
            for opt in it:
                if opt == "--window":
                    window = float(next(it))
                elif opt == "--sigma":
                    sigma = float(next(it))
                else:
                    print(f"[ERROR] Unknown option: {opt}. Type 'help remove_spikes'.")
                    return
        except StopIteration:
            print(f"[ERROR] Missing value for {opt}.")
            return
        except ValueError:
            print(f"[ERROR] Invalid value for {opt}.")
            return

        if window <= 0 or sigma <= 0:
            print("[ERROR] --window and --sigma must be > 0.")
            return

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return

        n_traces = 0
        n_spikes = 0
        for tr in traces:
            try:
                window_samples = int(round(window * tr.stats.sampling_rate))
                if window_samples < 3:
                    print(f"[ERROR] {tr.id}: window of {window} s is shorter than 3 samples.")
                    continue
                filtered, outliers, medians, mads, thresholds = hampel(tr.data, window_samples, sigma)
                tr.data = filtered
                n_traces += 1
                n_spikes += len(outliers)
                if len(outliers):
                    print(f"[INFO] {tr.id}: {len(outliers)} spike(s) removed.")
            except Exception as e:
                print(f"[ERROR] Failed to remove spikes from {tr.id}: {e}")

        print(f"[INFO] remove_spikes (window={window} s, sigma={sigma}): "
              f"{n_spikes} spike(s) removed in {n_traces} traces.")

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_wiener(self, args):
        """
        SAC-style adaptive Wiener (prediction-error) filter.
        The design window is the time window selected in the plot (utc_start / utc_end),
        or --start / --end. The filter is applied to the whole trace.

        Usage:
            wiener [--ncoeff <n>] [--mu off|on|<v>] [--epsilon off|on|<e>]
                   [--update sac|lms] [--start <time> --end <time>]
        Example:
            >> wiener --ncoeff 30
        """
        import warnings
        from obspy import UTCDateTime
        from surfquakecore.data_processing.processing_methods import wiener

        params = {"ncoeff": 30, "mu": "off", "epsilon": "off", "update": "sac"}
        t_start = getattr(self.plot_proj, "utc_start", None)
        t_end = getattr(self.plot_proj, "utc_end", None)

        def _mode_or_float(text):
            return text.lower() if text.lower() in ("off", "on") else float(text)

        tokens = list(args[1:])
        i = 0
        opt = None
        try:
            while i < len(tokens):
                opt = tokens[i]
                if opt in ("--start", "--end"):
                    value = tokens[i + 1]
                    i += 2
                    # allow the "date time" form split by the prompt into two tokens
                    if (i < len(tokens) and not tokens[i].startswith("--")
                            and ":" in tokens[i] and "T" not in value and ":" not in value):
                        value = f"{value}T{tokens[i]}"
                        i += 1
                    if opt == "--start":
                        t_start = UTCDateTime(value.strip('"\''))
                    else:
                        t_end = UTCDateTime(value.strip('"\''))
                    continue
                value = tokens[i + 1]
                i += 2
                if opt == "--ncoeff":
                    params["ncoeff"] = int(value)
                elif opt == "--mu":
                    params["mu"] = _mode_or_float(value)
                elif opt == "--epsilon":
                    params["epsilon"] = _mode_or_float(value)
                elif opt == "--update":
                    params["update"] = value.lower()
                else:
                    print(f"[ERROR] Unknown option: {opt}. Type 'help wiener'.")
                    return
        except IndexError:
            print(f"[ERROR] Missing value for {opt}.")
            return
        except ValueError as e:
            print(f"[ERROR] Invalid value for {opt}: {e}")
            return

        if params["update"] not in ("sac", "lms"):
            print("[ERROR] --update must be sac or lms.")
            return
        if not 2 <= params["ncoeff"] <= 100:
            print("[ERROR] --ncoeff must be between 2 and 100.")
            return

        if t_start is None or t_end is None:
            print("[ERROR] The design window is not set. Select it in the plot (right-click drag, "
                  "or keys 'u' = start and 'i' = end), or use --start/--end.")
            return
        if t_end <= t_start:
            print(f"[ERROR] Design window end ({t_end}) must be after start ({t_start}).")
            return

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return

        print(f"[INFO] Wiener filter, design window {t_start} -> {t_end}, "
              f"ncoeff={params['ncoeff']}, mu={params['mu']}, epsilon={params['epsilon']}, "
              f"update={params['update']}")

        done = 0
        for tr in traces:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    wiener(tr, window=(t_start, t_end), inplace=True, **params)
                for w in caught:
                    print(f"[WARN] {tr.id}: {w.message}")
                # keep the trace header clean (it may be written later to HDF5)
                info = tr.stats.pop("wiener", {})
                print(f"[INFO] {tr.id}: epsilon={info.get('epsilon')}, "
                      f"stable={info.get('stable')}, mu={info.get('mu', 0.0):.3g}")
                done += 1
            except Exception as e:
                print(f"[ERROR] Wiener filter failed for {tr.id}: {e} (trace left unchanged)")

        print(f"[INFO] Wiener filter applied to {done}/{len(traces)} traces.")
        if done == 0:
            return

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _select_traces(self, tokens):
        """
        Traces chosen by index on the displayed page, as used by 'spectrum'.

        tokens: arguments after the command name.
            []            -> all loaded traces (trace_list)
            ["all"]       -> all loaded traces (trace_list)
            ["0"]         -> displayed trace 0
            ["0,2"] / ["0", "2"] / ["1-3"]  -> several displayed traces
        Returns a list of Trace objects (the same objects stored in trace_list),
        or None if an index is invalid.
        """
        traces = getattr(self.plot_proj, "trace_list", [])
        if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
            return list(traces)

        displayed = list(getattr(self.plot_proj, "displayed_traces", None) or [])
        if not displayed:
            print("[WARN] No traces currently displayed.")
            return None

        selected = []
        for tok in ",".join(tokens).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                a, _, b = tok.partition("-")
                if not (a.isdigit() and b.isdigit()):
                    print(f"[ERROR] Invalid range '{tok}'. Use e.g. 1-3.")
                    return None
                a, b = sorted((int(a), int(b)))
                idx = list(range(a, b + 1))
            elif tok.isdigit():
                idx = [int(tok)]
            else:
                print(f"[ERROR] Invalid index '{tok}'. Use 0-{len(displayed) - 1}, a list (0,2), "
                      f"a range (1-3) or 'all'.")
                return None
            for i in idx:
                if not 0 <= i < len(displayed):
                    print(f"[ERROR] Index {i} out of range, use 0-{len(displayed) - 1}.")
                    return None
                if displayed[i] not in selected:
                    selected.append(displayed[i])
        return selected

    def _apply_to_selection(self, args, func, verb):
        """Apply func(tr) to the traces selected in args[1:] and replot."""
        traces = self._select_traces(args[1:])
        if traces is None:
            return
        if not traces:
            print("[WARN] No traces to process.")
            return

        done = 0
        for tr in traces:
            try:
                if func(tr) is not False:
                    done += 1
            except Exception as e:
                print(f"[ERROR] Failed to {verb} {tr.id}: {e}")

        target = "all traces" if len(args) < 2 or args[1].lower() == "all" else \
            ", ".join(tr.id for tr in traces)
        print(f"[INFO] {verb} applied to {done}/{len(traces)} trace(s): {target}")
        if done == 0:
            return

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_flip(self, args):
        """
        Flip the polarity of seismic traces in-place (amplitude inversion).

        Usage:
            flip [<index>|all]
            The index refers to the displayed page (as in 'spectrum').
            Without index, all loaded traces are flipped.
        Example:
            >> flip          # all traces
            >> flip 0        # first displayed trace
            >> flip 0,2      # displayed traces 0 and 2
            >> flip 1-3      # displayed traces 1, 2 and 3
        """
        from surfquakecore.data_processing.processing_methods import flip
        self._apply_to_selection(args, flip, "flip")

    def _cmd_reverse(self, args):
        """
        Reverse the data points of seismic traces in-place (time reversal).

        Usage:
            reverse [<index>|all]
            The index refers to the displayed page (as in 'spectrum').
            Without index, all loaded traces are reversed.
        Example:
            >> reverse       # all traces
            >> reverse 0     # first displayed trace
            >> reverse 0,2   # displayed traces 0 and 2
        """
        from surfquakecore.data_processing.processing_methods import reverse
        self._apply_to_selection(args, reverse, "reverse")

    def _cmd_back2future(self, args):
        """
        Restore the traces to their original state (as loaded), undoing all
        processing applied in this session (filter, rmean, taper, cut, rotate...).

        Usage:
            back2future
        Example:
            >> filter bandpass 0.1 1.0
            >> back2future
        """
        if not getattr(self.plot_proj, "original_traces", None):
            print("[WARN] back2future is disabled. Enable it in yout plot config file, back2future: True ")
            return

        self.plot_proj.restore_original()
        print(f"[INFO] Original waveforms restored ({len(self.plot_proj.trace_list)} traces).")
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_rmean(self, args):
        """
        Remove mean/trend from currently displayed traces.

        Usage:
            rmean [--method <simple|linear|constant|demean|polynomial|spline>]
        Example:
            >> rmean
            >> rmean --method linear
        """
        method = "simple"

        it = iter(args[1:])
        for arg in it:
            if arg == "--method":
                try:
                    method = next(it)
                except StopIteration:
                    print("[ERROR] Missing value after --method")
                    return
            else:
                print(f"[WARN] Unknown option: {arg}")

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return

        rmean_count = 0
        for tr in traces:
            try:
                success = tr.detrend(type=method)
                if success is not False:
                    rmean_count += 1
            except Exception as e:
                print(f"[ERROR] Failed to rmean {tr.id}: {e}")

        print(f"[INFO] rmean ('{method}') applied to {rmean_count} traces.")

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_taper(self, args):
        """
        Apply a taper to currently displayed traces.

        Usage:
            taper [--type <taper_type>] [--max_percentage <float>]
        Example:
            >> taper
            >> taper --type hann --max_percentage 0.1
        """
        taper_type = "cosine"
        max_percentage = 0.05

        it = iter(args[1:])
        for arg in it:
            if arg == "--type":
                try:
                    taper_type = next(it)
                except StopIteration:
                    print("[ERROR] Missing value after --type")
                    return
            elif arg == "--max_percentage":
                try:
                    max_percentage = float(next(it))
                except StopIteration:
                    print("[ERROR] Missing value after --max_percentage")
                    return
                except ValueError:
                    print("[ERROR] --max_percentage must be a number.")
                    return
            else:
                print(f"[WARN] Unknown option: {arg}")

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return

        taper_count = 0
        for tr in traces:
            try:
                tr.taper(max_percentage=max_percentage, type=taper_type)
                taper_count += 1
            except Exception as e:
                print(f"[ERROR] Failed to taper {tr.id}: {e}")

        print(f"[INFO] taper ('{taper_type}', max_percentage={max_percentage}) applied to {taper_count} traces.")

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_normalize(self, args):
        """
        Normalize the traces by their maximum absolute amplitude (ObsPy Stream.normalize).

        Usage:
            normalize [--mode trace|global]

        Modes:
            trace   (default) each trace divided by its own max |amplitude| -> each peaks at 1
            global  all traces divided by the max |amplitude| of all traces
                    -> relative amplitudes between traces are kept

        Example:
            >> normalize
            >> normalize --mode global
        """
        import numpy as np
        from obspy import Stream

        mode = "trace"
        it = iter(args[1:])
        for opt in it:
            if opt == "--mode":
                try:
                    mode = next(it).lower()
                except StopIteration:
                    print("[ERROR] Missing value for --mode.")
                    return
            else:
                print(f"[ERROR] Unknown option: {opt}. Type 'help normalize'.")
                return

        if mode not in ("trace", "global"):
            print("[ERROR] --mode must be trace or global.")
            return

        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to process.")
            return

        # ObsPy divides by the max without checking it: an all-zero trace would become NaN
        valid = [tr for tr in traces if tr.stats.npts and np.abs(tr.data).max() > 0]
        for tr in traces:
            if tr not in valid:
                print(f"[WARN] {tr.id}: zero or empty trace, skipped.")
        if not valid:
            print("[WARN] Nothing to normalize.")
            return

        try:
            Stream(valid).normalize(global_max=(mode == "global"))  # in place, same Trace objects
        except Exception as e:
            print(f"[ERROR] Normalization failed: {e}")
            return

        print(f"[INFO] normalize ({mode}) applied to {len(valid)}/{len(traces)} traces.")
        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _resolve_reference(self, ref_arg, displayed):
        """Index of the reference among the displayed traces (index or trace id). None if invalid."""
        ids = [tr.id for tr in displayed]
        if ref_arg in ids:
            return ids.index(ref_arg)
        try:
            ref = int(ref_arg)
        except ValueError:
            print(f"[ERROR] --ref must be an index or a displayed trace id, got '{ref_arg}'.")
            return None
        if not 0 <= ref < len(displayed):
            print(f"[ERROR] --ref out of range, use 0..{len(displayed) - 1}.")
            return None
        return ref

    def _compute_coherence(self, ref_trace, targets, trim=True, **kw):
        """
        Cross-spectral results (coherence / transfer function) of every target w.r.t. ref_trace,
        on the time window selected in the plot (copies, plotted traces are not modified).
        kw goes to TraceCrossSpectralResult.compute(). Returns a list ([] on error).
        """
        from obspy import Stream
        from surfquakecore.spectral.specrun import TraceCrossSpectralResult

        st = Stream([self._trace_in_window(tr) for tr in [ref_trace] + list(targets)])
        if any(tr.stats.npts < 2 for tr in st):
            print("[ERROR] Empty or too short time window.")
            return []
        try:
            results = TraceCrossSpectralResult.from_stream(st, reference=0, include_reference=False,
                                                           trim=trim, **kw)
        except Exception as e:
            print(f"[ERROR] Coherence failed: {e}")
            return []
        if not results:
            print("[ERROR] No cross-spectral result was computed.")
        return results

    def _cmd_coherence(self, args):
        """
        Coherence / transfer function of the displayed traces with respect to a reference trace.

        Usage:
            coh [--ref <index|trace_id>] [--kind both|transfer|coherence] [--axis loglog|xlog|linlin]
                [--method welch|multitaper] [--win <sec>] [--overlap <pct>] [--nw <n>]
                [--fmin <Hz>] [--fmax <Hz>] [--alpha <a>] [--trim True|False]

        To save the results use: save_tf coh ...

        Example:
            >> coh --ref 0 --kind both --win 20
        """
        displayed = list(getattr(self.plot_proj, "displayed_traces", []))
        if len(displayed) < 2:
            print("[WARN] Need at least two displayed traces.")
            return

        ref_arg, kind, axis_type, alpha, trim = "0", "both", "loglog", 0.05, True
        kw = {"method": "welch", "win": None, "overlap_percent": 50.0, "nw": 4.0,
              "linf": 0.0, "lsup": None}

        it = iter(args[1:])
        opt = None
        try:
            for opt in it:
                if opt == "--ref":
                    ref_arg = next(it)
                elif opt == "--kind":
                    kind = next(it).lower()
                elif opt == "--axis":
                    axis_type = next(it).lower()
                elif opt == "--method":
                    kw["method"] = next(it).lower()
                elif opt == "--win":
                    kw["win"] = float(next(it))
                elif opt == "--overlap":
                    kw["overlap_percent"] = float(next(it))
                elif opt == "--nw":
                    kw["nw"] = float(next(it))
                elif opt == "--fmin":
                    kw["linf"] = float(next(it))
                elif opt == "--fmax":
                    kw["lsup"] = float(next(it))
                elif opt == "--alpha":
                    alpha = float(next(it))
                elif opt == "--trim":
                    trim = self._as_bool(next(it))
                elif opt in ("--folder_path", "--no_compress"):
                    print(
                        "[ERROR] 'coh' no longer saves. Use: save_tf coh <index>|all --ref <ref> --folder_path <folder>")
                    return
                else:
                    print(f"[ERROR] Unknown option: {opt}. Type 'help coh'.")
                    return
        except StopIteration:
            print(f"[ERROR] Missing value for {opt}.")
            return
        except ValueError as e:
            print(f"[ERROR] Invalid value for {opt}: {e}")
            return

        if kind not in ("both", "transfer", "coherence") or axis_type not in ("loglog", "xlog", "linlin") \
                or kw["method"] not in ("welch", "multitaper"):
            print("[ERROR] --kind: both|transfer|coherence, --axis: loglog|xlog|linlin, "
                  "--method: welch|multitaper.")
            return

        ref = self._resolve_reference(ref_arg, displayed)
        if ref is None:
            return
        targets = [tr for i, tr in enumerate(displayed) if i != ref]

        results = self._compute_coherence(displayed[ref], targets, trim=trim, **kw)
        for r in results:
            try:
                r.plot(kind=kind, axis_type=axis_type, alpha=alpha)
            except Exception as e:
                print(f"[ERROR] {r.trace.id}: {e}")

        if results:
            print(f"[INFO] Coherence/transfer computed for {len(results)} trace(s) w.r.t. {displayed[ref].id}.")

    def _cmd_stack(self, args):
        """
        Stack traces using ObsPy's Stream.stack().

        Usage:
            stack                        # default: all displayed traces (mean)
            stack all
            stack 0,3,7                  # comma/space/range supported
            stack 0-5
            stack all --method mean      # mean (default)
            stack all --method sum       # linear stack scaled by N
            stack all --method pw:2      # phase-weighted, order=2
            stack all --method root:3    # root stack, order=3

        Notes:
            - Requires identical sampling intervals (delta); others are skipped.
            - Trims to common overlap before stacking.
            - Appends the stacked trace as ST.STACK..BHS and replots.
        """
        from obspy import Stream, UTCDateTime

        # --- choose source traces ---
        source = getattr(self.plot_proj, "displayed_traces", None) or getattr(self.plot_proj, "trace_list", [])
        if not source:
            print("[WARN] No traces available to stack.")
            return

        # --- parse args ---
        method = "mean"  # mean|sum|pw:k|root:k
        # collect tokens, allowing "0,3,7"
        raw_tokens = []
        for a in args[1:]:
            if a.startswith("--"):
                raw_tokens.append(a)
            else:
                raw_tokens.extend(a.split(","))

        idx_tokens, it = [], iter(raw_tokens)
        for t in it:
            if t == "--method":
                try:
                    method = next(it).lower()
                except StopIteration:
                    print("[ERROR] Missing value after --method")
                    return
            elif t.startswith("--"):
                print(f"[WARNING] Unknown option '{t}' ignored.")
            else:
                idx_tokens.append(t.strip())

        def expand_range(tok):
            try:
                a, b = tok.split("-")
                a, b = int(a), int(b)
                return list(range(min(a, b), max(a, b) + 1))
            except Exception:
                return None

        if not idx_tokens or (len(idx_tokens) == 1 and idx_tokens[0] in ("all", "default", "")):
            sel_idx = list(range(len(source)))
        else:
            sel = []
            for tok in idx_tokens:
                if not tok or tok.lower() == "all":
                    sel = list(range(len(source)))
                    break
                if "-" in tok and tok.replace("-", "").isdigit():
                    rng = expand_range(tok)
                    if rng is not None:
                        sel += rng
                        continue
                if tok.isdigit():
                    sel.append(int(tok))
                else:
                    print(f"[WARN] Ignoring invalid index token '{tok}'.")
            sel_idx = sorted(set(i for i in sel if 0 <= i < len(source)))

        if not sel_idx:
            print("[WARN] No valid indices to stack.")
            return

        # --- enforce same delta & gather traces ---
        ref_delta = getattr(source[sel_idx[0]].stats, "delta", None)
        keep = []
        for i in sel_idx:
            tr = source[i]
            d = getattr(tr.stats, "delta", None)
            if d is None or abs(d - ref_delta) > 1e-9:
                print(f"[WARN] Skip {i} ({tr.id}) due to mismatched delta ({d}) vs ref ({ref_delta}).")
                continue
            keep.append(tr)
        if not keep:
            print("[WARN] No traces left after sampling checks.")
            return

        # --- trim to common overlap (prevents odd starttimes in stack) ---
        try:
            t1 = max(tr.stats.starttime for tr in keep)
            t2 = min(tr.stats.endtime for tr in keep)
        except Exception as e:
            print(f"[ERROR] Failed to determine overlap: {e}")
            return
        if not (isinstance(t1, UTCDateTime) and isinstance(t2, UTCDateTime) and t2 > t1):
            print("[ERROR] No common time overlap among selected traces.")
            return

        trimmed = Stream(tr.copy().trim(starttime=t1, endtime=t2, pad=False) for tr in keep)
        if len(trimmed) == 0:
            print("[WARN] Nothing to stack after trimming.")
            return

        # --- map --method → stack_type ---
        stack_type = "linear"
        post_scale = 1.0
        if method == "mean":
            stack_type = "linear"
        elif method == "sum":
            stack_type = "linear"
            post_scale = float(len(trimmed))  # linear gives mean → scale to sum
        elif method.startswith("pw:"):
            try:
                order = float(method.split(":", 1)[1])
                stack_type = ("pw", order)
            except Exception:
                print("[WARN] Bad pw order; using default pw:2.")
                stack_type = ("pw", 2.0)
        elif method.startswith("root:"):
            try:
                order = float(method.split(":", 1)[1])
                stack_type = ("root", order)
            except Exception:
                print("[WARN] Bad root order; using root:2.")
                stack_type = ("root", 2.0)
        else:
            print(f"[WARN] Unknown method '{method}', defaulting to mean.")
            stack_type = "linear"

        # --- perform stack with ObsPy ---
        # npts_tol/time_tol keep things robust to tiny off-by-ones; we trimmed anyway.
        stacked_stream = trimmed.copy().stack(group_by="all", stack_type=stack_type, npts_tol=1, time_tol=0.0)
        if len(stacked_stream) != 1:
            print("[ERROR] Unexpected stack result.")
            return
        stack_tr = stacked_stream[0]

        # sum scaling if requested
        if post_scale != 1.0:
            stack_tr.data = (stack_tr.data * post_scale).astype(trimmed[0].data.dtype, copy=False)
            stack_tr.stats.stack["type"] = "sum-linear"  # annotate

        # plotting
        self.plot_proj._plot_stack(stack_tr)

    @staticmethod
    def _rename_rotated_channels(stream, method):
        """Rename channel codes after rotation to reflect new components."""
        component_map = {
            "NE->RT": {"N": "R", "1": "R", "Y": "R",
                       "E": "T", "2": "T", "X": "T"},
            "->LQT": {"Z": "L", "N": "Q", "1": "Q", "Y": "Q",
                      "E": "T", "2": "T", "X": "T"},
            "ZNE->LQT": {"Z": "L", "N": "Q", "1": "Q", "Y": "Q",
                         "E": "T", "2": "T", "X": "T"},
            "->ZNE": {}  # ObsPy already renames these
        }
        mapping = component_map.get(method, {})
        for tr in stream:
            last = tr.stats.channel[-1].upper()
            if last in mapping:
                tr.stats.channel = tr.stats.channel[:-1] + mapping[last]

    def _cmd_rotate(self, args):
        """
        Rotate three-component seismograms and rename channels accordingly.

        Usage:
            rotate NE->RT                        # uses back_azimuth from trace header (geodetic)
            rotate NE->RT <back_azimuth>         # uses a single global back_azimuth
            rotate ZNE->LQT                      # uses baz and inclination from trace header
            rotate ->LQT <back_azimuth> [inclination]   # same as ZNE->LQT
            rotate ->ZNE                         # orient 1/2, Y/X... to true Z/N/E (needs inventory)
            rotate ZNE->LQT <back_azimuth> [inclination]

        If an inventory is loaded (-i), the sensors are first oriented to true Z/N/E with
        the azimuth and dip of each channel (OBS, misoriented sensors). Add --no_inventory
        to skip it and only rename 1/2, Y/X to N/E.

        Examples:
            >> rotate NE->RT
            >> rotate NE->RT 45.0
            >> rotate ->LQT 45.0 10.0
            >> rotate ->ZNE
            >> rotate NE->RT --no_inventory
        """
        from obspy import Stream
        from collections import defaultdict
        from surfquakecore.data_processing.seismicUtils import SeismicUtils

        VALID_METHODS = ["NE->RT", "->LQT", "->ZNE", "ZNE->LQT"]

        # --no_inventory: do not orient the sensors with the metadata
        use_inventory = "--no_inventory" not in args
        args = [a for a in args if a != "--no_inventory"]
        inventory = getattr(self.plot_proj, "inventory", None) if use_inventory else None

        if len(args) < 2:
            print("Usage: rotate <method> [back_azimuth] [inclination] [--no_inventory]")
            print(f"Available methods: {', '.join(VALID_METHODS)}")
            return

        method = args[1]

        if method not in VALID_METHODS:
            print(f"[ERROR] Unknown rotation method '{method}'. Available: {', '.join(VALID_METHODS)}")
            return

        # Parse optional global back_azimuth and inclination
        back_azimuth_global = None
        inclination_global = 0.0

        try:
            if len(args) >= 3:
                back_azimuth_global = float(args[2])
            if len(args) >= 4:
                inclination_global = float(args[3])
        except ValueError:
            print("[ERROR] back_azimuth and inclination must be numeric values.")
            return

        # Get traces
        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to rotate.")
            return

        # Trim to common time window (max starttime → min endtime) per station group
        # This is required for ObsPy rotate to work correctly
        try:
            stream_raw = Stream(traces)

            # Trim per station group: each group of 3 components must share the same time window
            station_groups_raw = defaultdict(list)
            for tr in stream_raw:
                key = (tr.stats.network, tr.stats.station, tr.stats.location)
                station_groups_raw[key].append(tr)

            trimmed_stream = Stream()
            for station_key, station_traces in station_groups_raw.items():
                if len(station_traces) < 2:
                    # Single component — nothing to rotate, keep as is
                    trimmed_stream += Stream(station_traces)
                    continue

                t_start = max(tr.stats.starttime for tr in station_traces)
                t_end = min(tr.stats.endtime for tr in station_traces)

                if t_end <= t_start:
                    print(f"[WARN] No common time overlap for station "
                          f"{station_key[0]}.{station_key[1]}.{station_key[2]} — skipping trim.")
                    trimmed_stream += Stream(station_traces)
                    continue

                for tr in station_traces:
                    trimmed_stream += Stream([tr.copy().trim(starttime=t_start, endtime=t_end)])

                print(f"[INFO] {station_key[0]}.{station_key[1]} trimmed to "
                      f"{t_start} → {t_end}")

        except Exception as e:
            print(f"[ERROR] Could not trim traces to common window: {e}")
            return

        # Orientation from the metadata: 1/2, Y/X... -> true Z/N/E (azimuth/dip of each channel)
        if inventory is not None:
            try:
                trimmed_stream, n_zne, n_zne_skip = SeismicUtils.rotate_to_zne_with_inventory(
                    trimmed_stream, inventory)
                print(f"[INFO] Orientation from inventory: {n_zne} station groups rotated to ZNE, "
                      f"{n_zne_skip} not rotated.")
            except Exception as e:
                print(f"[ERROR] Orientation with the inventory failed: {e}")
                return
        elif method == "->ZNE":
            if use_inventory:
                print("[ERROR] 'rotate ->ZNE' needs an inventory with the azimuth and dip of "
                      "each channel (load it with -i).")
            else:
                print("[ERROR] 'rotate ->ZNE' cannot be used with --no_inventory.")
            return

        # ->ZNE: the orientation above is the whole job
        if method == "->ZNE":
            self.plot_proj.trace_list = list(trimmed_stream)
            self.plot_proj.clear_plot()
            self.prompt_active = False
            self._exit_code = "replot"
            return

        # Standardize components to ZNE before rotating (1/2, Y/X not oriented above are renamed)
        try:
            stream = SeismicUtils.standardize_to_NE_components(trimmed_stream, verbose=True)
        except Exception as e:
            print(f"[ERROR] Could not standardize components: {e}")
            return

        # '->LQT' is not an ObsPy method: it is kept as a shortcut of 'ZNE->LQT'
        if method == "->LQT":
            method = "ZNE->LQT"

        # Rotate station by station. Angles: the global ones if given, otherwise each station's
        # header (geodetic baz/inc, -1 placeholders rejected). ObsPy renames the channels itself.
        try:
            rotated_stream, rotated_count, skipped_count = SeismicUtils.rotate_per_station(
                stream, method, back_azimuth=back_azimuth_global,
                inclination=inclination_global if back_azimuth_global is not None else None)
        except Exception as e:
            print(f"[ERROR] Rotation failed: {e}")
            return

        print(f"[INFO] Rotation '{method}' complete: "
              f"{rotated_count} station groups rotated, {skipped_count} not rotated.")

        # Update trace_list and replot
        self.plot_proj.trace_list = list(rotated_stream)
        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_filter(self, args):
        """
        Apply a filter to currently displayed traces.

        Usage:
            filter <type> <fmin> <fmax> [--corners <int>] [--zerophase <bool>] [--ripple <float>]
        Example:
            >> filter bandpass 0.1 1.0 --corners 4 --zerophase True
        """
        if len(args) < 4:
            print("Usage: filter <type> <fmin> <fmax> [--corners <int>] [--zerophase <bool>] ...")
            return

        filter_type = args[1]
        try:
            fmin = float(args[2])
            fmax = float(args[3])
        except ValueError:
            print("[ERROR] fmin and fmax must be numbers.")
            return

        # Parse optional kwargs
        kwargs = {}
        it = iter(args[4:])
        for arg in it:
            if arg.startswith("--"):
                key = arg[2:]
                try:
                    val = next(it)
                    # Try to cast to appropriate type
                    if val.lower() in ["true", "false"]:
                        val = val.lower() == "true"
                    elif "." in val:
                        val = float(val)
                    else:
                        val = int(val)
                    kwargs[key] = val
                except (StopIteration, ValueError):
                    print(f"[ERROR] Invalid or missing value for --{key}")
                    return

        # Apply filter to each displayed trace
        traces = getattr(self.plot_proj, "trace_list", [])
        if not traces:
            print("[WARN] No traces to filter.")
            return

        filtered_count = 0
        for tr in traces:
            try:
                success = filter_trace(tr, type=filter_type, fmin=fmin, fmax=fmax, **kwargs)
                if success is not False:
                    filtered_count += 1
            except Exception as e:
                print(f"[ERROR] Failed to filter {tr.id}: {e}")

        print(f"[INFO] Filter applied to {filtered_count} traces.")

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_spectrogram(self, args):
        """
        Usage:
            spectrogram <index> [<win_sec> <overlap%>] [<clip>]
                        [--method fft|multitaper]
                        [--nw <NW>] [--dates]
        """

        if len(args) < 2:
            print(
                "Usage: spectrogram <index> "
                "[<win_sec> <overlap%>] [<clip>] "
                "[--method fft|multitaper] "
                "[--nw <NW>] [--dates]")
            return

        try:
            idx = int(args[1])

            # --------------------------------------------------
            # Defaults
            # --------------------------------------------------
            win = 5.0
            overlap = 50.0
            clip = None

            method = "fft"
            nw = None

            # Plot absolute dates on the x axis
            dates = False

            tokens = args[2:]
            positional = []

            i = 0

            while i < len(tokens):

                tok = tokens[i]

                # ----------------------------------------------
                # METHOD
                # ----------------------------------------------
                if tok == "--method":

                    if i + 1 >= len(tokens):
                        print("Error: --method requires a value " "(multitaper or fft)")
                        return

                    method = tokens[i + 1].lower()

                    if method not in ("multitaper", "fft"):
                        print("Error: method must be " "'multitaper' or 'fft'")
                        return

                    i += 2

                # ----------------------------------------------
                # NW
                # ----------------------------------------------
                elif tok == "--nw":

                    if i + 1 >= len(tokens):
                        print("Error: --nw requires a numeric value")
                        return

                    try:
                        nw = float(tokens[i + 1])

                    except ValueError:
                        print("Error: NW must be numeric")
                        return

                    i += 2

                # ----------------------------------------------
                # DATES
                # Boolean flag: does not consume another token
                # ----------------------------------------------
                elif tok == "--dates":
                    dates = True
                    i += 1

                # ----------------------------------------------
                # POSITIONAL ARGUMENT
                # ----------------------------------------------
                else:

                    positional.append(tok)
                    i += 1

            # --------------------------------------------------
            # Handle clip
            #
            # If the last positional value is negative,
            # interpret it as the dB clipping level.
            # --------------------------------------------------
            if positional:

                try:

                    if float(positional[-1]) < 0:
                        clip = float(positional[-1])

                        positional = (positional[:-1])

                except ValueError:
                    pass

            # --------------------------------------------------
            # Window / overlap
            # --------------------------------------------------
            if len(positional) >= 1:
                win = float(positional[0])

            if len(positional) >= 2:
                overlap = float(positional[1])

            if len(positional) > 2:
                print("Error: Too many positional arguments.")
                return

            print(idx, win, overlap, clip, method, nw, dates)

            # --------------------------------------------------
            # Final call
            # --------------------------------------------------
            self.plot_proj._plot_spectrogram(idx, win, overlap, clip=clip, method=method, nw=nw, dates=dates)

        except ValueError as exc:

            print(f"Error parsing spectrogram arguments: {exc}")

        except ValueError as e:

            print("Error:", e)

        except (ValueError, IndexError):
            print("Error: index, win_sec, overlap%, clip, nw, k must be numeric where applicable.")

    @staticmethod
    def _check_spectrum_params(mode, order, nsig):
        """Validate order / nsig for a spectrum mode. Returns an error message or None."""
        if mode not in SPECTRUM_MODES:
            return f"Invalid mode '{mode}'. Use: {', '.join(SPECTRUM_MODES)}"
        if mode in PARAMETRIC_MODES and order < 1:
            return "--order must be >= 1"
        if mode in PSEUDO_MODES:
            if nsig is None:
                return (f"--mode {mode} needs --nsig: 2 per real sinusoid you expect "
                        f"(e.g. --nsig 2 for one tone)")
            if not 0 < nsig < order:
                return f"--nsig must be > 0 and smaller than --order ({order})"
        return None

    def _cmd_spectrum(self, args):
        """
        Plot amplitude spectrum.

        Usage:
            spectrum <index>|all [axis_type] [--mode <mode>] [--order <n>] [--nsig <n>] [--scaling fourier|asd]

        Scaling (same for every mode):
            fourier (default)  Fourier amplitude |X|·dt [unit·s]   transients / earthquakes
            asd                amplitude spectral density [unit/√Hz]   continuous noise

        Modes:
            fft (default), multitaper
            burg, yule, covar, modcovar, minvar   parametric, use --order (default 20)
            music, ev                              pseudo-spectra, need --nsig (2 per sinusoid) and --order

        Examples:
            spectrum 0
            spectrum all loglog --mode multitaper
            spectrum 0 --mode burg --order 30
            spectrum 0 --mode music --order 20 --nsig 4
            spectrum all --mode multitaper --scaling asd
        """
        usage = ("Usage: spectrum <index>|all [axis_type] [--mode fft|multitaper|burg|yule|covar|modcovar|"
                 "minvar|music|ev] [--order <n>] [--nsig <n>] [--scaling fourier|asd]")

        mode, order, nsig, scaling = "fft", 20, None, "fourier"
        order_given = nsig_given = False
        rest = []
        i = 0
        opt = None
        try:
            while i < len(args):
                a = args[i]
                # accept both "--opt value" and "--opt=value"
                if a.startswith("--") and "=" in a:
                    opt, value = a.split("=", 1)
                    i += 1
                elif a in ("--mode", "--order", "--nsig", "--scaling"):
                    opt = a
                    if i + 1 >= len(args):
                        print(f"[ERROR] {opt} needs a value. {usage}")
                        return
                    value = args[i + 1]
                    i += 2
                elif a.startswith("--"):
                    print(f"[ERROR] Unknown option '{a}'. {usage}")
                    return
                else:
                    rest.append(a)
                    i += 1
                    continue

                if opt == "--mode":
                    mode = value.lower()
                elif opt == "--order":
                    order, order_given = int(value), True
                elif opt == "--nsig":
                    nsig, nsig_given = int(value), True
                elif opt == "--scaling":
                    scaling = value.lower()
                    if scaling not in ("fourier", "asd"):
                        print(f"[ERROR] --scaling must be fourier or asd. {usage}")
                        return
                else:
                    print(f"[ERROR] Unknown option '{opt}'. {usage}")
                    return
        except ValueError:
            print(f"[ERROR] {opt} must be an integer.")
            return
        args = rest

        error = self._check_spectrum_params(mode, order, nsig)
        if error:
            print(f"[ERROR] {error}")
            return

        if mode not in PARAMETRIC_MODES and (order_given or nsig_given):
            print(f"[WARN] --order/--nsig are ignored with --mode {mode}.")
        elif mode not in PSEUDO_MODES and nsig_given:
            print(f"[WARN] --nsig is only used by music and ev, ignored with --mode {mode}.")

        if len(args) < 2 or len(args) > 3:
            print(usage)
            return

        target = args[1]
        axis_type = args[2] if len(args) == 3 else "loglog"

        if axis_type not in ("loglog", "xlog", "ylog", "linlin"):
            print("[ERROR] axis_type must be loglog, xlog, ylog or linlin.")
            return

        kw = {"axis_type": axis_type, "mode": mode, "scaling": scaling}
        if mode in PARAMETRIC_MODES:
            kw["order"] = order
        if mode in PSEUDO_MODES:
            kw["nsig"] = nsig

        if target == "all":
            self.plot_proj._plot_all_spectra(**kw)
        elif target.isdigit():
            self.plot_proj._plot_single_spectrum(int(target), **kw)
        else:
            print("[ERROR] Invalid spectrum command")

    def _cmd_cwt(self, args):
        """
        Run continuous wavelet transform.

        Wavelets: Complex Morlet (cm), Mexican Hat (mh), Paul (pa).
        'param' is the number of cycles for cm (6 recommended) and the order m for pa
        (integer, 4 is the standard value). It is ignored for mh.

        Usage:
            cwt <index> <wavelet> <param> [<fmin> <fmax>] [<clip> (negative value)] [--dates]
        Example:
            >> cwt 0 cm 6
            >> cwt 0 pa 4 1 20 -40 --dates
        """
        usage = ("Usage: cwt <index> <cm|mh|pa> <param> "
                 "[<fmin> <fmax>] [<clip> (negative value)] [--dates]")

        if len(args) < 4:
            print(usage)
            return

        wavelet_codes = {"cm": "cm", "complex_morlet": "cm", "morlet": "cm",
                         "mh": "mh", "mexican_hat": "mh",
                         "pa": "pa", "paul": "pa"}

        try:
            # Optional dates flag
            dates = "--dates" in args
            if dates:
                args = [arg for arg in args if arg != "--dates"]

            idx = int(args[1])

            wavelet = wavelet_codes.get(args[2].lower())
            if wavelet is None:
                print(f"[ERROR] Unknown wavelet '{args[2]}'. Use cm, mh or pa.")
                return

            param = float(args[3])
            if wavelet == "pa" and (param < 1 or param != int(param)):
                print("[ERROR] For Paul (pa), param is the order m: an integer >= 1.")
                return
            if wavelet == "cm" and param <= 0:
                print("[ERROR] For Complex Morlet (cm), param (cycles) must be > 0.")
                return

            clip = None
            fmin = fmax = None

            # Clip value: last argument, if negative
            if len(args) >= 5 and float(args[-1]) < 0:
                clip = float(args[-1])
                extra_args = args[4:-1]
            else:
                extra_args = args[4:]

            # fmin / fmax, both or neither
            if len(extra_args) == 2:
                fmin = float(extra_args[0])
                fmax = float(extra_args[1])
                if not 0 < fmin < fmax:
                    print("[ERROR] Need 0 < fmin < fmax.")
                    return
            elif len(extra_args) != 0:
                print("[ERROR] Must provide both fmin and fmax, or neither.")
                return

            kwargs = {"clip": clip, "dates": dates}
            if fmin is not None:
                kwargs["fmin"] = fmin
                kwargs["fmax"] = fmax

            self.plot_proj._plot_wavelet(idx, wavelet, param, **kwargs)

        except ValueError:
            print("[ERROR] index, param, fmin, fmax and clip must be numeric where applicable.")
            print(usage)

    def _cmd_smap(self, args):
        """
        Run slowness map analysis and show output.

        Usage: smap [--method fk] [--fmin 0.8][--fmax 2.2] [--smax 0.3] [--grid 0.05] [--nsignals 1]
        """
        # Default parameters
        params = {
            "method": "FK",
            "fmin": 0.8,
            "fmax": 2.2,
            "smax": 0.3,
            "slow_grid": 0.01,
            "nsignals": 1}

        # Allowed keys and their types
        valid_keys = {
            "method": str,
            "fmin": float,
            "fmax": float,
            "smax": float,
            "grid": float,
            "nsignals": int}  # maps to slow_grid

        # Parse arguments
        it = iter(args[1:])  # Skip 'beam'
        for arg in it:
            if arg.startswith("--"):
                key = arg[2:]
                if key not in valid_keys:
                    print(f"[WARNING] Unknown option '--{key}' ignored.")
                    continue
                try:
                    val_str = next(it)
                    val = valid_keys[key](val_str)
                    if key == "grid":
                        params["slow_grid"] = val
                    else:
                        params[key] = val
                except (StopIteration, ValueError):
                    print(f"[ERROR] Invalid value for --{key}")
                    return

        print(f"[INFO] Running beamforming method '{params['method']}' with parameters: {params}")

        try:
            self.plot_proj._slowness_map(**params)
        except Exception as e:
            print(f"[ERROR] Beamforming run failed: {e}")

    def _cmd_beam(self, args):
        """
        Run beamforming analysis and show output.

        Usage:
            beam [--method fk] [--fmin 0.8] [--fmax 2.2] [--smax 0.3]
                 [--grid 0.05] [--win 3] [--overlap 0.1]

        Options:
            --method    Beamforming method: fk (default), capon, etc.
            --fmin      Minimum frequency (Hz)
            --fmax      Maximum frequency (Hz)
            --smax      Maximum slowness (s/km)
            --grid      Slowness grid spacing
            --win       Time window length (s)
            --overlap   Overlap percentage (0-1)
        """

        # Default parameters
        params = {
            "method": "FK",
            "fmin": 0.8,
            "fmax": 2.2,
            "smax": 0.3,
            "slow_grid": 0.05,
            "timewindow": 3,
            "overlap": 0.05,
        }

        # Allowed keys and their types
        valid_keys = {
            "method": str,
            "fmin": float,
            "fmax": float,
            "smax": float,
            "grid": float,  # maps to slow_grid
            "win": float,  # maps to timewindow
            "overlap": float,
        }

        # Parse arguments
        it = iter(args[1:])  # Skip 'beam'
        for arg in it:
            if arg.startswith("--"):
                key = arg[2:]
                if key not in valid_keys:
                    print(f"[WARNING] Unknown option '--{key}' ignored.")
                    continue
                try:
                    val_str = next(it)
                    val = valid_keys[key](val_str)
                    if key == "grid":
                        params["slow_grid"] = val
                    elif key == "win":
                        params["timewindow"] = val
                    else:
                        params[key] = val
                except (StopIteration, ValueError):
                    print(f"[ERROR] Invalid value for --{key}")
                    return

        print(f"[INFO] Running beamforming method '{params['method']}' with parameters: {params}")

        try:
            self.plot_proj._run_fk(**params)
        except Exception as e:
            print(f"[ERROR] Beamforming run failed: {e}")

    def _cmd_prev(self, args):
        if self.plot_proj.current_page > 0:
            print("[INFO] Returning to previous subplot set...")
            self.plot_proj.current_page -= 1
            self.plot_proj.clear_plot()
            self.prompt_active = False
            self._exit_code = "replot"
        else:
            print("[INFO] Already at the first page.")

    def _cmd_type(self, args):
        """
        Change the plotting mode.
        Usage: plot_type <standard|overlay|record>
        """
        if len(args) != 2:
            print(f"Usage: plot_type <{'|'.join(self.plot_proj.available_modes)}>")
            return

        new_mode = args[1].lower()
        if new_mode not in self.plot_proj.available_modes:
            print(
                f"[ERROR] Unknown mode '{new_mode}'. Available plot types: {', '.join(self.plot_proj.available_modes)}")
            return

        self.plot_proj.plot_config["plot_type"] = new_mode
        print(f"[INFO] Plot type changed to '{new_mode}'")
        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_write(self, args):

        """
        Write currently displayed traces to disk in HDF5 format.

        Usage:
            write --folder_path <output_folder>
        """

        import os
        folder_path = None

        # Parse argument for folder path
        it = iter(args[1:])
        for arg in it:
            if arg == "--folder_path":
                try:
                    folder_path = self.make_abs(next(it))
                except StopIteration:
                    print("[ERROR] Missing value after --folder_path")
                    return

        if not folder_path:
            print("[ERROR] --folder_path must be specified")
            return

        # Ensure the output directory exists
        if not os.path.exists(folder_path):
            try:
                os.makedirs(folder_path)
                print(f"[INFO] Created folder: {folder_path}")
            except Exception as e:
                print(f"[ERROR] Failed to create folder '{folder_path}': {e}")
                return

        # Get displayed traces only
        displayed_traces = getattr(self.plot_proj, "displayed_traces", None)
        if not displayed_traces:
            print("[WARN] No traces currently displayed to write.")
            return

        try:
            if args[-1].lower() == "--all":
                self._write_files(self.plot_proj.trace_list, folder_path)
            else:
                self._write_files(displayed_traces, folder_path)

        except Exception as e:
            print(f"[ERROR] Failed to write displayed traces: {e}")

        # self.plot_proj.trace_list

    def _write_files(self, stream, output_folder):
        """
        Write each trace in the stream to a unique file in HDF5 format.

        Parameters
        ----------
        stream : obspy.Stream
            Stream to be written.
        output_folder : str
            Folder where files should be written.
        """
        import os

        errors = False

        for tr in stream:
            try:
                t1 = tr.stats.starttime
                base_name = f"{tr.id}.D.{t1.year}.{t1.julday}"
                path_output = os.path.join(output_folder, base_name)

                counter = 1
                while os.path.exists(path_output + ".h5"):
                    path_output = os.path.join(output_folder, f"{base_name}_{counter}")
                    counter += 1

                path_output += ".h5"

                print(f"[INFO] {tr.id} - Writing to {path_output}")
                tr.write(path_output, format="H5")

            except Exception as e:
                errors = True
                print(f"[ERROR] Could not write {tr.id}: {e}")

        if errors:
            print(f"[WARN] Writing finished with some errors.")
        else:
            print(f"[INFO] All traces written successfully to: {output_folder}")

    @staticmethod
    def _parse_cut_time(tokens, i):
        """
        Time value starting at tokens[i]. Accepts '2026-11-20T10:00:00', a date and a time
        split by the prompt into two tokens ('2026-11-20' '10:00:00'), with or without quotes.
        Returns (UTCDateTime, next index).
        """
        from obspy import UTCDateTime
        value = tokens[i].strip('"\'')
        j = i + 1
        if (j < len(tokens) and not tokens[j].startswith("--") and ":" in tokens[j]
                and "T" not in value and ":" not in value):
            value = f"{value}T{tokens[j].strip(chr(34) + chr(39))}"
            j += 1
        return UTCDateTime(value), j

    @staticmethod
    def _cut_one(tr, t1, t2):
        """
        Copy of tr cut to [t1, t2] (no padding: only the real data inside the window),
        or None if tr has no data inside the window.
        """
        if tr.stats.endtime <= t1 or tr.stats.starttime >= t2:
            return None
        tr_cut = tr.copy().trim(starttime=t1, endtime=t2, pad=False)
        return tr_cut if tr_cut.stats.npts > 0 else None

    def _cmd_cut(self, args):
        """
        Cut traces based on a phase, reference, absolute UTC start/end or the window
        selected in the plot (keys 'u' / 'i' or right-click drag).
        Traces without data inside the window are dropped (use 'b2f' to recover them).

        Usage:
            cut
            cut --phase <name> <t_before> <t_after>
            cut --reference <t_before> <t_after>
            cut --start <YYYY-MM-DD HH:MM:SS> --end <YYYY-MM-DD HH:MM:SS>
        """
        from obspy import UTCDateTime

        traces = list(getattr(self.plot_proj, "trace_list", []))
        if not traces:
            print("[WARN] No traces to cut.")
            return

        windows = []  # (trace, t1, t2)

        # Case 1: absolute time cut
        if "--start" in args or "--end" in args:
            try:
                t1, _ = self._parse_cut_time(args, args.index("--start") + 1)
                t2, _ = self._parse_cut_time(args, args.index("--end") + 1)
            except (ValueError, IndexError) as e:
                print(f"[ERROR] Use: cut --start <YYYY-MM-DD HH:MM:SS> --end <YYYY-MM-DD HH:MM:SS> ({e})")
                return
            windows = [(tr, t1, t2) for tr in traces]

        # Case 2: phase-based cut (window around the last pick of that phase in each trace)
        elif "--phase" in args:
            try:
                i = args.index("--phase")
                phase_name = args[i + 1]
                t_before = float(args[i + 2])
                t_after = float(args[i + 3])
            except (IndexError, ValueError):
                print("[ERROR] Usage: cut --phase <name> <t_before> <t_after>")
                return
            for tr in traces:
                picks = [p for p in getattr(tr.stats, "picks", []) or []
                         if p.get("phase", "").lower() == phase_name.lower()]
                if not picks:
                    print(f"[WARN] Trace {tr.id} missing phase '{phase_name}' — skipped.")
                    continue
                phase_time = UTCDateTime(float(picks[-1]["time"]))
                windows.append((tr, phase_time - t_before, phase_time + t_after))

        # Case 3: reference-based cut
        elif "--reference" in args:
            try:
                i = args.index("--reference")
                t_before = float(args[i + 1])
                t_after = float(args[i + 2])
            except (IndexError, ValueError):
                print("[ERROR] Usage: cut --reference <t_before> <t_after>")
                return
            ref_time = getattr(self.plot_proj, "last_reference", None)
            if not ref_time:
                print("[ERROR] No reference time found (key 'w' in the plot). Cannot cut.")
                return
            windows = [(tr, ref_time - t_before, ref_time + t_after) for tr in traces]

        # Case 4: window selected in the plot
        elif len(args) == 1 and isinstance(getattr(self.plot_proj, "utc_start", None), UTCDateTime) \
                and isinstance(getattr(self.plot_proj, "utc_end", None), UTCDateTime):
            windows = [(tr, self.plot_proj.utc_start, self.plot_proj.utc_end) for tr in traces]

        else:
            print("[ERROR] You must specify --phase, --reference, --start/--end or "
                  "select the time window in the plot")
            return

        new_traces, dropped = [], []
        for tr, t1, t2 in windows:
            if t2 <= t1:
                print(f"[ERROR] {tr.id}: end of the window ({t2}) must be after start ({t1}).")
                return
            try:
                tr_cut = self._cut_one(tr, t1, t2)
            except Exception as e:
                print(f"[ERROR] Could not cut {tr.id}: {e}")
                continue
            if tr_cut is None:
                dropped.append(f"{tr.id} ({tr.stats.starttime.strftime('%Y-%m-%d %H:%M:%S')})")
            else:
                new_traces.append(tr_cut)

        if not new_traces:
            print("[WARN] No trace has data inside the window. Nothing was cut.")
            return

        if dropped:
            msg = f"[INFO] {len(dropped)} trace(s) without data in the window removed: {', '.join(dropped)}."
            if getattr(self.plot_proj, "original_traces", None):
                msg += " Use 'b2f' to recover them."
            print(msg)

        self.plot_proj.trace_list = new_traces
        self.plot_proj.current_page = 0
        self.plot_proj.clear_plot()
        print(f"[INFO] Cutting complete. {len(new_traces)} trace(s) updated and replotted.")
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_concat(self, args):
        """
        Concatenate traces by station/component using ObsPy's merge method.

        Usage:
            concat
        Notes:
            - This applies to all traces in trace_list.
            - Overlapping segments are handled with default 'interpolate'.
        """
        from obspy import Stream

        try:

            trace_list = getattr(self.plot_proj, "displayed_traces", [])
            if not trace_list:
                print("[WARN] No traces currently displayed.")
                return

            st = Stream(trace_list)
            print(f"[INFO] Merging {len(st)} trace segments...")

            st.merge(method=1, fill_value='interpolate')  # method=1 = interpolate across gaps
            self.plot_proj.trace_list = list(st)

            # Reset plot
            self.plot_proj.current_page = 0
            self.plot_proj.clear_plot()
            self.prompt_active = False
            self._exit_code = "replot"

            print(f"[INFO] Concatenation complete. Now {len(st)} traces after merge.")

        except Exception as e:
            print(f"[ERROR] Failed to concatenate traces: {e}")

    def _cmd_shift(self, args):
        """
        Align traces by phase pick time or theoretical arrival.

        Usage:
            shift --phase <phase_name>
            shift --phase_theo <phase_name>
        """
        from obspy import UTCDateTime

        # --- Determine phase argument type ---
        phase_name = None
        phase_source = None
        for key in ["--phase", "--phase_theo"]:
            if key in args:
                try:
                    idx = args.index(key)
                    phase_name = args[idx + 1]
                    phase_source = key
                    break
                except (IndexError, ValueError):
                    print(f"[ERROR] Usage: shift {key} <phase_name>")
                    return

        if not phase_name:
            print("[ERROR] You must specify --phase or --phase_theo <phase_name>")
            return

        shifted_count = 0

        # --- Process each trace ---
        for tr in self.plot_proj.trace_list:
            pick_time = None

            if phase_source == "--phase":
                picks = getattr(tr.stats, "picks", [])
                for pick in picks:
                    if pick.get("phase") == phase_name:
                        pick_time = pick.get("time")  # already a timestamp
                        break

            elif phase_source == "--phase_theo":
                arrivals = tr.stats.get("geodetic", {}).get("arrivals", [])
                for arr in arrivals:
                    if arr.get("phase") == phase_name:
                        pick_time = arr.get("time")  # timestamp expected
                        break

            if pick_time is not None:
                try:
                    pick_time_utc = UTCDateTime(pick_time)
                    shift_amount = pick_time_utc - tr.stats.starttime
                    tr.stats.starttime = UTCDateTime(0)  # Align all to zero
                    samples_to_shift = int(shift_amount / tr.stats.delta)

                    if samples_to_shift >= len(tr.data):
                        print(f"[WARN] Shift exceeds trace length for {tr.id} — skipping.")
                        continue

                    tr.data = tr.data[samples_to_shift:]  # Rough shift
                    shifted_count += 1
                except Exception as e:
                    print(f"[ERROR] Failed to shift {tr.id}: {e}")
            else:
                print(f"[WARN] Phase '{phase_name}' not found in {tr.id}")

        if shifted_count == 0:
            print("[WARN] No traces were shifted.")
            return

        # Replot from beginning (done by the plot once the prompt returns)
        self.plot_proj.current_page = 0
        self.plot_proj.clear_plot()
        print(f"[INFO] Shifted {shifted_count} traces by phase '{phase_name}' and replotted.")
        self.prompt_active = False
        self._exit_code = "replot"

    def _cmd_pm(self, args):
        """
        Run particle motion analysis for current displayed stream.
        Usage: pm
        """
        from collections import defaultdict

        trace_list = getattr(self.plot_proj, "displayed_traces", [])
        if not trace_list:
            print("[WARN] No traces currently displayed.")
            return

        utc_start = getattr(self.plot_proj, "utc_start", None)
        utc_end = getattr(self.plot_proj, "utc_end", None)
        if not (utc_start and utc_end):
            print("[ERROR] plot_proj.utc_start and utc_end must be set.")
            return

        # Group traces by (net, sta, loc)
        grouped = defaultdict(list)
        for tr in trace_list:
            key = (tr.stats.network, tr.stats.station, tr.stats.location)
            grouped[key].append(tr)

        valid_sets = []
        accepted_combos = [
            ("Z", "N", "E"),
            ("Z", "1", "2"),
            ("Z", "Y", "X")
        ]

        for key, traces in grouped.items():
            comp_map = {tr.stats.channel[-1].upper(): tr for tr in traces}

            for names in accepted_combos:
                if all(c in comp_map for c in names):
                    # Reorder as Z, N, E regardless of naming
                    z, n, e = comp_map[names[0]].copy(), comp_map[names[1]].copy(), comp_map[names[2]].copy()
                    print(f"[INFO] Mapping channels {names} → Z, N, E for station {key[1]}")

                    try:
                        # Trim to common interval
                        for tr in (z, n, e):
                            tr.trim(starttime=utc_start, endtime=utc_end, pad=True, fill_value=0)

                        min_len = min(len(z.data), len(n.data), len(e.data))
                        z.data, n.data, e.data = z.data[:min_len], n.data[:min_len], e.data[:min_len]

                        valid_sets.append((z, n, e))
                    except Exception as err:
                        print(f"[WARN] Failed trimming for station {key[1]}: {err}")
                    break  # only process the first valid combo

        if not valid_sets:
            print("[WARN] No valid 3-component sets (ZNE, Z12, ZYX) found.")
            return

        for z, n, e in valid_sets:
            print(f"[INFO] Plotting particle motion for {z.id}")
            self.plot_proj.plot_particle_motion(z, n, e)

    def _cmd_xcorr(self, args):
        """
        Cross-correlate current traces with respect to a reference (master) trace.

        Usage:
            xcorr [--ref <index|trace_id>] [--mode <mode>] [--normalize <normalize>] [--trim True|False]

        Example:
            >> xcorr --ref 0 --mode full --normalize full --trim True
            >> xcorr --ref ES.ELOB..HHZ
        """
        self._run_cross_correlation(args, conv=False)

    def _cmd_conv(self, args):
        """
        Convolve current traces with respect to a reference (master) trace.

        Usage:
            conv [--ref <index|trace_id>] [--mode <mode>] [--trim True|False]

        Example:
            >> conv --ref 0 --mode full --trim True
            >> conv --ref ES.ELOB..HHZ
        """
        self._run_cross_correlation(args, conv=True)

    def _run_cross_correlation(self, args, conv=False):
        """Shared parser/runner of xcorr (conv=False) and conv (conv=True)."""
        from obspy import Stream
        from surfquakecore.data_processing.processing_methods import apply_cross_correlation

        cmd = "conv" if conv else "xcorr"
        label = "Convolution" if conv else "Cross-correlation"

        # Default parameters
        params = {
            "mode": "full",
            "normalize": "full",
            "trim": True,
        }
        ref_arg = "0"

        # Parse arguments
        it = iter(args[1:])
        opt = None
        try:
            for opt in it:
                if opt == "--ref":
                    ref_arg = next(it)
                elif opt == "--mode":
                    params["mode"] = next(it)
                elif opt == "--normalize":
                    params["normalize"] = next(it)
                elif opt == "--trim":
                    params["trim"] = self._as_bool(next(it))
                else:
                    print(f"[ERROR] Unknown option: {opt}. Type 'help {cmd}'.")
                    return
        except StopIteration:
            print(f"[ERROR] Missing value for {opt}.")
            return
        except ValueError as e:
            print(f"[ERROR] Invalid value for {opt}: {e}")
            return

        if params["mode"] not in ("full", "valid", "same"):
            print("[ERROR] --mode must be full, valid or same.")
            return

        # Input stream
        stream = list(getattr(self.plot_proj, "trace_list", []))
        if not stream:
            print(f"[ERROR] No traces available for {label.lower()}.")
            return

        # Reference: position in the trace list, or a trace id
        ref = self._resolve_reference(ref_arg, stream)
        if ref is None:
            return
        params["reference"] = ref

        print(f"[INFO] Running {label.lower()} with reference {stream[ref].id}: {params}")

        try:
            cc_stream = apply_cross_correlation(Stream(stream), **params, conv=conv)
            if len(cc_stream) == 0:
                print(f"[ERROR] {label} produced no traces.")
                return
            self.plot_proj.trace_list = list(cc_stream)
            self.plot_proj.current_page = 0
            self.plot_proj.clear_plot()
            print(f"[INFO] {label} complete. {len(cc_stream)} traces plotted.")
            self.prompt_active = False
            self._exit_code = "replot"  # ← señal nueva
        except Exception as e:
            print(f"[ERROR] {label} failed: {e}")

    @staticmethod
    def _as_bool(value):
        v = value.lower()
        if v in ("true", "t", "yes", "1"):
            return True
        if v in ("false", "f", "no", "0"):
            return False
        raise ValueError("use True or False")

    def _cmd_deconv(self, args):
        """
        Water-level spectral deconvolution of the displayed traces with respect
        to a reference trace (Clayton & Wiggins, 1976).

        Usage:
            deconv [--ref <index|trace_id>] [--water <c>] [--gauss <a>] [--tshift <sec>]
                   [--normalize True|False] [--trim True|False] [--taper <fraction>]

        Example:
            >> deconv --ref ES.ELOB..HHZ --water 0.01 --gauss 2.5 --tshift 10
        """
        from obspy import Stream
        from surfquakecore.data_processing.processing_methods import deconvolve

        trace_list = list(getattr(self.plot_proj, "displayed_traces", []))
        if not trace_list:
            print("[WARN] No traces currently displayed.")
            return

        # Defaults (names match deconvolve())
        params = {
            "water_level": 0.01,
            "gaussian_filter": None,
            "tshift": 0.0,
            "normalize": True,
            "trim": True,
            "taper_pct": 0.05,
        }
        ref_arg = "0"

        # Parse arguments
        it = iter(args[1:])
        opt = None
        try:
            for opt in it:
                if opt == "--ref":
                    ref_arg = next(it)
                elif opt in ("--water", "--water_level"):
                    params["water_level"] = float(next(it))
                elif opt in ("--gauss", "--gaussian"):
                    params["gaussian_filter"] = float(next(it))
                elif opt == "--tshift":
                    params["tshift"] = float(next(it))
                elif opt == "--normalize":
                    params["normalize"] = self._as_bool(next(it))
                elif opt == "--trim":
                    params["trim"] = self._as_bool(next(it))
                elif opt == "--taper":
                    params["taper_pct"] = float(next(it))
                else:
                    print(f"[ERROR] Unknown option: {opt}. Type 'help deconv'.")
                    return
        except StopIteration:
            print(f"[ERROR] Missing value for {opt}.")
            return
        except ValueError as e:
            print(f"[ERROR] Invalid value for {opt}: {e}")
            return

        # Reference: position among the displayed traces, or a trace id
        ids = [tr.id for tr in trace_list]
        if ref_arg in ids:
            ref = ids.index(ref_arg)
        else:
            try:
                ref = int(ref_arg)
            except ValueError:
                print(f"[ERROR] --ref must be an index or one of the displayed trace ids, got '{ref_arg}'.")
                return
        if not 0 <= ref < len(trace_list):
            print(f"[ERROR] --ref out of range, use 0..{len(trace_list) - 1}.")
            return
        params["reference"] = ref

        # Sanity checks
        if params["water_level"] < 0:
            print("[ERROR] --water must be >= 0.")
            return
        if params["gaussian_filter"] is not None and params["gaussian_filter"] <= 0:
            print("[ERROR] --gauss must be > 0.")
            return
        if not 0 <= params["taper_pct"] <= 0.5:
            print("[ERROR] --taper must be between 0 and 0.5.")
            return

        print(f"[INFO] Deconvolving {len(trace_list)} traces with reference "
              f"{trace_list[ref].id}: {params}")

        try:
            dc_stream = deconvolve(Stream(trace_list), **params)
            if len(dc_stream) == 0:
                print("[ERROR] Deconvolution produced no traces.")
                return

            self.plot_proj.trace_list = list(dc_stream)
            self.plot_proj.current_page = 0
            self.plot_proj.clear_plot()
            self.prompt_active = False
            self._exit_code = "replot"
            print(f"[INFO] Deconvolution complete. {len(dc_stream)} traces.")
        except Exception as e:
            print(f"[ERROR] Deconvolution failed: {e}")

    def _apply_algebra(self, args):
        """
        Apply algebraic expression to the stream traces
        result = ta.evaluate("exp(tr1) + sin(tr2) * sqrt(abs(tr3))")
        result = ta.evaluate("tr1 + tr2, tr1 - tr2")
        """

        from surfquakecore.algebra.trace_algebra import TraceAlgebra
        from obspy import Stream

        # Parse arguments: everything after --expression is the formula,
        # since the formula itself contains spaces (tr1 + tr2) and was
        # already split into separate tokens by run()'s cmd_line.split().
        expression = None
        if "--expression" in args:
            idx = args.index("--expression")
            remainder = args[idx + 1:]
            if not remainder:
                print("[WARN] No expression argument, set --expression and your formula")
                return
            expression = " ".join(remainder).strip()
            # Defensive: run() tokenizes with plain str.split(), which does not
            # strip shell-style quotes. If the user wraps the expression in
            # quotes out of habit (e.g. --expression "tr1 + tr2"), remove them
            # so the evaluator doesn't choke on a leading/trailing " or '.
            if len(expression) >= 2 and expression[0] in "\"'" and expression[-1] == expression[0]:
                expression = expression[1:-1].strip()
        else:
            print("[WARN] No expression argument, set --expression and your formula")
            return

        trace_list = getattr(self.plot_proj, "displayed_traces", [])

        if not trace_list:
            print("[WARN] No traces currently displayed.")
            return

        try:
            st = Stream(trace_list)
            ta = TraceAlgebra(st, output_label="ALG", trim=True, fill_gaps=True, resample=False)

            self.plot_proj.trace_list = list(ta.evaluate(expression=expression))

            # Reset plot
            self.plot_proj.current_page = 0
            self.plot_proj.clear_plot()
            self.prompt_active = False
            self._exit_code = "replot"

        except Exception as e:
            print(f"[ERROR] Failed to apply math expression: {e}")

    @staticmethod
    def _as_mode(value):
        value = value.lower()
        if value == "welch":
            value = "fft"
        if value not in SPECTRUM_MODES:
            raise ValueError(f"use one of: {', '.join(SPECTRUM_MODES)} (welch = fft)")
        return value

    @staticmethod
    def _as_wavelet(value):
        value = value.lower()
        if value not in ("cm", "mh", "pa"):
            raise ValueError("use cm, mh or pa")
        return value

    @staticmethod
    def _as_scaling(value):
        value = str(value).lower()
        if value not in ("fourier", "asd"):
            raise ValueError("must be fourier or asd")
        return value

    def _cmd_save_tf(self, args):
        """
        Save an analysis product of the displayed traces to disk.

        Usage:
            save <product> <index>|all --folder_path <folder> [--mode fft|multitaper] [--no_compress]

        Products:
            spectrum (sp)       amplitude spectrum, saved as <trace_id>.D.<year>.<julday>.sp
            spectrogram (spec)  spectrogram, saved as <trace_id>.D.<year>.<julday>.spec
            cwt                 scalogram, saved as <trace_id>.D.<year>.<julday>.cwt
            coh (tf)            coherence + transfer function of the selected trace(s) --ref, saved as .coh

        Examples:
            >> save spectrum 0 --folder_path ./spectra
            >> save sp all --folder_path ./spectra --mode multitaper

        Files can be loaded again with TraceSpectrumResult.from_pickle(path).
        """
        # To add a new product: write a _save_<product>(traces, opts) method and register it here
        savers = {
            "spectrum": self._save_spectrum,
            "sp": self._save_spectrum,
            "spectrogram": self._save_spectrogram,
            "spec": self._save_spectrogram,
            "cwt": self._save_cwt,
            "coh": self._save_coherence,
            "tf": self._save_coherence,
            "coherence": self._save_coherence,
        }

        usage = ("Usage: save_tf <spectrum|spectrogram|cwt|coh> <index>|all --folder_path <folder> "
                 "[--mode <mode>] [--order <n>] [--nsig <n>] [--scaling fourier|asd] "
                 "[--ref <index|trace_id>] [--no_compress]")

        if len(args) < 3:
            print(usage)
            return

        saver = savers.get(args[1].lower())
        if saver is None:
            print(f"[ERROR] Unknown product '{args[1]}'. Available: spectrum (sp), spectrogram (spec), cwt, coh (tf).")
            return

        opts = self._parse_save_options(args[3:])
        if opts is None:
            return
        if not opts["folder_path"]:
            print(f"[ERROR] --folder_path must be specified. {usage}")
            return

        is_spectrum = saver == self._save_spectrum
        if not is_spectrum and opts["mode"] in PARAMETRIC_MODES:
            print(f"[ERROR] --mode {opts['mode']} is only available for 'spectrum' "
                  f"(spectrogram/coh: fft or multitaper).")
            return
        if is_spectrum:
            error = self._check_spectrum_params(opts["mode"], opts["order"], opts["nsig"])
            if error:
                print(f"[ERROR] {error}")
                return

        # Which traces
        displayed = getattr(self.plot_proj, "displayed_traces", None)
        if not displayed:
            print("[WARN] No traces currently displayed to save.")
            return

        target = args[2]
        if target == "all":
            traces = list(displayed)
        elif target.isdigit() and int(target) < len(displayed):
            traces = [displayed[int(target)]]
        else:
            print(f"[ERROR] Invalid index '{target}'. Use 0-{len(displayed) - 1} or 'all'.")
            return

        # Make sure the output folder exists (same behaviour as 'write')
        try:
            os.makedirs(opts["folder_path"], exist_ok=True)
        except OSError as e:
            print(f"[ERROR] Failed to create folder '{opts['folder_path']}': {e}")
            return

        start = getattr(self.plot_proj, "utc_start", None)
        end = getattr(self.plot_proj, "utc_end", None)
        if start is not None or end is not None:
            print(f"[INFO] Time window: {start.isoformat() if start else 'trace start'} -> "
                  f"{end.isoformat() if end else 'trace end'} "
                  f"(saved on a cut copy, plotted traces are not modified)")
        else:
            print("[INFO] No time window set: saving the full traces.")

        saver(traces, opts)

    def _parse_save_options(self, tokens):
        """Parse the options of 'save_tf'. Returns a dict, or None if an option is invalid."""
        opts = {"folder_path": None, "mode": "fft", "compress": True,
                "win": 5.0, "overlap": 50.0, "nw": None,  # spectrogram / coh
                "wavelet": "cm", "param": 6.0, "fmin": None, "fmax": None,  # cwt / coh
                "ref": "0", "trim": True,  # coh
                "order": 20, "nsig": None,  # parametric spectrum
                "scaling": "fourier",  # spectrum: fourier | asd
                "given": set()}  # options typed by the user

        # option -> (key in opts, converter)
        value_opts = {
            "--folder_path": ("folder_path", self.make_abs),
            "--mode": ("mode", self._as_mode),
            "--method": ("mode", self._as_mode),  # same name used by the 'spectrogram' command
            "--win": ("win", float),
            "--overlap": ("overlap", float),
            "--nw": ("nw", float),
            "--wavelet": ("wavelet", self._as_wavelet),
            "--param": ("param", float),
            "--fmin": ("fmin", float),
            "--fmax": ("fmax", float),
            "--ref": ("ref", str),
            "--trim": ("trim", self._as_bool),
            "--order": ("order", int),
            "--nsig": ("nsig", int),
            "--scaling": ("scaling", self._as_scaling),
        }

        it = iter(tokens)
        for tok in it:
            if tok == "--no_compress":
                opts["compress"] = False
                continue
            if tok not in value_opts:
                print(f"[ERROR] Unknown option '{tok}'.")
                return None
            key, convert = value_opts[tok]
            try:
                raw = next(it)
            except StopIteration:
                print(f"[ERROR] Missing value after {tok}")
                return None
            try:
                opts[key] = convert(raw)
                opts["given"].add(key)
            except ValueError as e:
                print(f"[ERROR] Invalid value '{raw}' for {tok}: {e}")
                return None
        return opts

    def _trace_in_window(self, trace):
        """Copy of the trace trimmed to the time window selected in the plot (if any)."""
        tr = trace.copy()
        start = getattr(self.plot_proj, "utc_start", None)
        end = getattr(self.plot_proj, "utc_end", None)
        if start is not None or end is not None:
            tr.trim(starttime=start, endtime=end)
        return tr

    def _save_spectrum(self, traces, opts):
        from surfquakecore.spectral.specrun import TraceSpectrumResult

        saved = 0
        for trace in traces:
            try:
                tr = self._trace_in_window(trace)
                if tr.stats.npts < 2:
                    print(f"[WARN] {trace.id}: empty or too short window, skipped.")
                    continue
                result = TraceSpectrumResult(tr)
                result.compute_spectrum(method=opts["mode"], order=opts["order"], nsig=opts["nsig"],
                                        scaling=opts.get("scaling", "fourier"))
                result.to_pickle(opts["folder_path"], compress=opts["compress"])
                saved += 1
            except Exception as e:
                print(f"[ERROR] {trace.id}: could not save spectrum: {e}")

        print(f"[INFO] Spectrum ({opts['mode']}) saved for {saved}/{len(traces)} trace(s) "
              f"in {opts['folder_path']}")

    def _save_spectrogram(self, traces, opts):
        from surfquakecore.spectral.specrun import TraceSpectrogramResult

        if opts["win"] <= 0 or not (0 <= opts["overlap"] < 100):
            print("[ERROR] --win must be > 0 and --overlap must be in [0, 100).")
            return

        saved = 0
        for trace in traces:
            try:
                tr = self._trace_in_window(trace)
                if tr.stats.npts < 2:
                    print(f"[WARN] {trace.id}: empty or too short window, skipped.")
                    continue
                if round(opts["win"] * tr.stats.sampling_rate) >= tr.stats.npts:
                    print(f"[WARN] {trace.id}: window of {opts['win']} s is not shorter than the data "
                          f"({tr.stats.npts * tr.stats.delta:.1f} s), skipped.")
                    continue

                result = TraceSpectrogramResult(tr)
                result.compute_spectrogram(win=opts["win"], overlap_percent=opts["overlap"],
                                           method=opts["mode"], nw=opts["nw"])
                result.to_pickle(opts["folder_path"], compress=opts["compress"])
                saved += 1
            except Exception as e:
                print(f"[ERROR] {trace.id}: could not save spectrogram: {e}")

        print(f"[INFO] Spectrogram ({opts['mode']}, win={opts['win']} s, overlap={opts['overlap']}%) "
              f"saved for {saved}/{len(traces)} trace(s) in {opts['folder_path']}")

    def _save_cwt(self, traces, opts):
        from surfquakecore.spectral.cwtrun import TraceCWTResult

        saved = 0
        for trace in traces:
            try:
                tr = self._trace_in_window(trace)
                if tr.stats.npts < 2:
                    print(f"[WARN] {trace.id}: empty or too short window, skipped.")
                    continue

                # same defaults as the 'cwt' plotting command
                fmin = opts["fmin"] if opts["fmin"] is not None else 0.5
                fmax = opts["fmax"] if opts["fmax"] is not None else tr.stats.sampling_rate // 2
                if fmin >= fmax:
                    print(f"[WARN] {trace.id}: fmin ({fmin}) must be lower than fmax ({fmax}), skipped.")
                    continue

                result = TraceCWTResult(tr)
                result.compute_cwt(wavelet_type=opts["wavelet"], param=opts["param"],
                                   fmin=fmin, fmax=fmax)
                result.to_pickle(opts["folder_path"], compress=opts["compress"])
                saved += 1
            except Exception as e:
                print(f"[ERROR] {trace.id}: could not save cwt: {e}")

        print(f"[INFO] CWT (wavelet={opts['wavelet']}, param={opts['param']}) "
              f"saved for {saved}/{len(traces)} trace(s) in {opts['folder_path']}")

    def _save_coherence(self, traces, opts):
        displayed = list(getattr(self.plot_proj, "displayed_traces", []))
        ref = self._resolve_reference(opts["ref"], displayed)
        if ref is None:
            return
        ref_trace = displayed[ref]

        # the reference never goes against itself
        targets = [tr for tr in traces if tr is not ref_trace]
        if not targets:
            print(f"[ERROR] The selected trace is the reference ({ref_trace.id}). "
                  f"Select another index, 'all', or change --ref.")
            return
        if not (0 <= opts["overlap"] < 100):
            print("[ERROR] --overlap must be in [0, 100).")
            return

        kw = {"method": "multitaper" if opts["mode"] == "multitaper" else "welch",
              "win": opts["win"] if "win" in opts["given"] else None,
              "overlap_percent": opts["overlap"],
              "nw": opts["nw"] if opts["nw"] is not None else 4.0,
              "linf": opts["fmin"] if opts["fmin"] is not None else 0.0,
              "lsup": opts["fmax"]}

        results = self._compute_coherence(ref_trace, targets, trim=opts["trim"], **kw)

        saved = 0
        for r in results:
            try:
                r.to_pickle(opts["folder_path"], compress=opts["compress"])
                saved += 1
            except Exception as e:
                print(f"[ERROR] {r.trace.id}: could not save coherence: {e}")

        print(f"[INFO] Coherence ({kw['method']}) w.r.t. {ref_trace.id} saved for "
              f"{saved}/{len(targets)} trace(s) in {opts['folder_path']}")

    def _cmd_post_script(self, args):

        """
        Run an external Python script against the current stream.

        The script must define: def process(stream): ... return stream

        Usage:
            runpy <path_to_script.py>
        """

        from obspy import Stream

        if len(args) < 2:
            print("[ERROR] Usage: post_script <path_to_script.py>")
            return

        script_path = args[1]
        if not os.path.isfile(script_path):
            print(f"[ERROR] Script not found: {script_path}")
            return

        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("user_post_script", script_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            if not hasattr(module, "process"):
                print("[ERROR] Script must define a 'process(stream)' function.")
                return

            stream = Stream(traces=self.plot_proj.trace_list)
            result = module.process(stream)

            if result is not None:
                self.plot_proj.trace_list = list(result)
                print(f"[INFO] post_script '{script_path}' applied successfully.")
            else:
                print("[WARN] Script returned None — trace_list left unchanged.")

        except Exception as e:
            print(f"[ERROR] post_script failed: {e}")
            return

        self.plot_proj.clear_plot()
        self.prompt_active = False
        self._exit_code = "replot"

    def _help_groups(self):
        return {
            "Navigation": [
                ("n", "Next trace page"),
                ("b", "Previous trace page"),
                ("p", "Return to picking mode"),
                ("back2future/ b2f", "Restore original waveforms (undo all processing)"),
                ("exit", "Close interactive session"),
                ("history [N]", "Show the last N commands entered at the prompt (default 10)")
            ],

            "Signal Processing": [
                ("algebra", "Apply a Math expression on traces"),
                ("rmean", "Remove mean on traces"),
                ("taper", "Apply taper window on traces"),
                ("normalize / norm", "Normalize traces (each by its own max, or by the global max)"),
                ("denoise", "Wavelet (DWT) denoising"),
                ("diff / int", "Differentiate / integrate the traces"),
                ("remove_response", "Remove the instrument response (needs inventory)"),
                ("synch", "Synchronise the traces (MCCC or common start time)"),
                ("flip [idx]", "Flip the polarity of traces (all, or one/several by index)"),
                ("remove_spikes", "Remove spikes with the Hampel filter (median/MAD)"),
                ("wiener", "Prediction-error (Wiener) filter designed on the selected window"),
                ("rq", "Remove the seismic Q factor (SAC RQ): exp(pi R f / Q C) gain"),
                ("reverse [idx]", "Reverse traces in time (all, or one/several by index)"),
                ("filter", "Apply signal filtering"),
                ("cut", "Trim traces using picks or UTC times"),
                ("concat", "Merge trace segments, no parameters needed"),
                ("rotate", "Rotate seismic components"),
                ("shift", "Align traces by phase arrivals"),
                ("write", "Export traces to HDF5"),
            ],

            "Spectral Analysis": [
                ("spectrum / sp", "Plot amplitude spectrum"),
                ("spectrogram / spec", "Plot multitaper spectrogram"),
                ("cwt", "Continuous wavelet transform"),
                ("coh / tf", "Coherence and Transfer Function"),
                ("save_tf", "Save Time-Frequency Analysis"),
            ],

            "Array Processing": [
                ("beam", "FK beamforming analysis"),
                ("smap", "Slowness map estimation"),
                ("stack", "Trace stacking"),
                ("xcorr", "Cross-correlate traces"),
                ("conv", "Convolve traces"),
                ("deconv", "Water-level deconvolution against a reference trace"),
            ],

            "Polarization & Picking": [
                ("pm", "Particle motion analysis"),
                ("load_picks", "Import picks from file (NLL file format): load_picks --file <file_path> "
                               "[--start <time>] [--end <time>] [--all]"),
                ("plot_type", "Change plotting mode (standard, record, overlay)"),
            ],

            "Seismogram Information": [
                ("info", "Show trace headers"),
            ],

            "Run python script": [
                ("runpy", "Run your own script"),
                ("macro / batch", "Run the commands of a text file, one per line"),
                ("show_mode on|off", "Redraw the plot after each command (on, default) or not"),
                ("pause [seconds]", "Pause (Enter or N seconds), e.g. between macro steps"),
            ],
        }

    def _print_general_help(self):

        title = "SurfQuake Interactive Plot Console"

        print()
        print("╔" + "═" * 62 + "╗")
        print(f"║ {title:^60} ║")
        print("╚" + "═" * 62 + "╝")

        print()

        width = 22

        for section, commands in self._help_groups().items():

            print(f"▸ {section}")
            print("  " + "─" * 58)

            for cmd, desc in commands:
                print(f"  {cmd:<{width}} {desc}")

            print()

        print()
        print(" >> help <command> , Show detailed command usage information: e.g >> help filter")
        print()

    def _cmd_help(self, args):
        """
        Show general help or detailed help for a specific command.
        Usage:
            help               → show list of all commands
            help <command>     → show detailed help for that command
        """

        # Detailed help content per command
        detailed_help = {
            "n": """
        n
            Show the next page of traces (traces_per_fig traces per page).

            Example:
                >> n
        """,
            "b": """
        b
            Show the previous page of traces.

            Example:
                >> b
        """,
            "p": """
        p
            Leave the prompt and go back to the figure (picking mode): double
            click or 'e' to pick, keys 1-6 for quick picks, 'd' to delete a
            pick, 'v' to open the prompt again. Inside a macro, 'p' stops it.

            Example:
                >> p
        """,
            "exit": """
        exit
            Close the figure and end the interactive session. Picks are saved
            as you make them (pick_output_file), nothing else is asked.

            Example:
                >> exit
        """,
            "help": """
        help [command]
            Without arguments: list of all commands by group.
            With a command (or its alias): its usage, options and examples.

            Examples:
                >> help
                >> help filter
                >> help b2f
        """,
            "info": """
        info
            Print the headers of all loaded traces (id, times, sampling rate,
            samples, picks, coordinates and event data when available), three
            traces side by side.

            Example:
                >> info
        """,
            "plot_type": """
        plot_type <standard|overlay|record>
            Change how the traces are drawn and redraw:
                standard  one trace per subplot, by pages
                overlay   all traces in the same axes
                record    record section (traces sorted by distance or date,
                          see record_option in the plotting config)

            Example:
                >> plot_type record
        """,
            "concat": """
        concat
            Merge the segments of the same trace id (same network, station,
            location and channel) into one trace with ObsPy merge. Gaps and
            overlaps are filled by interpolation. Applies to the displayed
            traces; goes back to the first page.

            Example:
                >> concat
        """,
            "load_picks": """
        load_picks --file <path> [--delim <char>] [--start <time>] [--end <time>] [--all]
            Load picks from a pick table with header (ISP / NLLoc input or the
            SurfQuake pick file), single or multi-event, and draw them. Later
            edits are written back to that file in the same format.

            Only picks inside the time span of the loaded traces are loaded
            (an event is loaded when any of its picks is inside). The rest is
            not drawn but stays in the file: it is written back when picks are
            saved. A warning is printed when many events / picks are loaded.

            Parameters:
                --file   pick file
                --delim  column delimiter, default whitespace (e.g. ',' or ';')
                --start  load only picks from this time  (YYYY-MM-DDTHH:MM:SS)
                --end    load only picks up to this time
                --all    no time limit: load every pick of the file

            From the plotting config: auto_load_pick_file, pick_start, pick_end.

            Examples:
                >> load_picks --file picks.txt
                >> load_picks --file nll_input.txt --start 2021-01-26T21:10:00 --end 2021-01-26T21:20:00
                >> load_picks --file picks.csv --delim , --all
        """,
            "denoise": """
        denoise [--wavelet <name>] [--threshold <t>]
            Wavelet (DWT) denoising, as the processing step wavelet_denoise:
            soft-threshold of the detail coefficients of every level.

            Parameters:
                --wavelet    db2..db20, sym2..sym8, coif..., default sym4
                --threshold  relative to the largest coefficient of each level
                             (0-1), default 0.04

            Examples:
                >> denoise
                >> denoise --wavelet db6 --threshold 0.1
        """,
            "diff": """
        diff [--method gradient|spectral]
            Differentiate the traces (displacement -> velocity -> acceleration).
            Default method: gradient.

            Example:
                >> diff --method spectral
        """,
            "int": """
        int [--method cumtrapz|spline|spectral]
            Integrate the traces (acceleration -> velocity -> displacement).
            Default method: cumtrapz. Consider 'rmean' and 'taper' before.

            Example:
                >> int --method spectral
        """,
            "remove_response": """
        remove_response [--units DISP|VEL|ACC|WA] [--pre_filt f1 f2 f3 f4] [--water_level <dB>]
            Remove the instrument response with the inventory loaded with the
            plot (-i), or simulate a Wood-Anderson seismograph (WA).

            Parameters:
                --units        DISP, VEL (default), ACC or WA
                --pre_filt     4 increasing corner frequencies in Hz (default none)
                --water_level  in dB, default 60

            Example:
                >> remove_response --units DISP --pre_filt 0.05 0.1 20 25
        """,
            "synch": """
        synch [mccc|starttime]
            Synchronise the traces (as the processing step synch).
                mccc       (default) multichannel cross-correlation: finds the
                           relative delays from the waveforms (no picks needed;
                           all traces with the same sampling rate)
                starttime  every trace starts at the same reference time

            Picks keep their absolute times, so the pick file stays valid; they
            are not drawn on traces moved away from them. 'b2f' undoes it.
            For alignment on a phase use 'shift'.

            Examples:
                >> cut
                >> synch
                >> synch starttime
        """,
            "pause": """
        pause [seconds]
            Pause: without a number wait until Enter is pressed, with a number
            wait that many seconds. If the traces changed, the plot is redrawn
            first (also while a macro runs with show_mode off), so a macro can
            be watched step by step.

            Example (macro file):
                filter bandpass 1 10
                pause 2
                denoise
                pause
        """,

            "show_mode": """
        show_mode [on|off]
            Redraw the seismograms after every command that changes the traces
            (on, default), or not (off). With 'off' you can run many commands
            quickly and look at the result once; the commands still work on
            the processed traces of the current page.

            Without argument it shows the current value.
            Switching it 'on' (or 'p', back to picking mode) redraws the plot
            if the traces changed meanwhile.
            A macro switches it off while it runs and puts the previous value
            back at the end.

            Examples:
                >> show_mode off
                >> filter bandpass 1 10
                >> cut --start "2021-01-26 21:43:30" --end "2021-01-26 21:44:30"
                >> show_mode on
        """,

            "macro": """
        macro <file> [--keep-going]
        batch <file> [--keep-going]
            Run the commands written in a text file, one per line, one after
            another, exactly as if you typed them at the prompt.

            File example (my_processing.txt):
                # comments start with '#', empty lines are ignored
                rmean
                taper --max_percentage 0.05
                filter bandpass 1 10 --corners 4
                cut --start "2021-01-26 21:43:30" --end "2021-01-26 21:44:30"
                spectrum all

            Notes:
                - show_mode is off while the macro runs: the plot is redrawn
                  once at the end (put 'show_mode on' in the file to see
                  every step).
                - 'p' or 'exit' in the file end the macro (and the prompt).
                - An unknown or failing command stops the macro;
                  --keep-going runs the rest anyway.
                - A macro can call another macro (max 5 levels, never itself).
                - Relative paths in the file are relative to the folder where
                  you started surfquake, not to the macro file.

            Examples:
                >> macro my_processing.txt
                >> batch ~/macros/prefilter.txt --keep-going
        """,

            "history": """
        history [N]
            Show the last N commands entered at the prompt (default 10).

            Examples:
                >> history
                >> history 20
        """,
            "save_tf": """
        Save an analysis product of the displayed traces to disk.

        Usage:
            save <product> <index>|all --folder_path <folder> [--mode fft|multitaper] [--no_compress]

        Products and options:
            spectrum (sp)       --mode fft|multitaper|burg|yule|covar|modcovar|minvar|music|ev (fft)
                                --order <n> (20, parametric modes)  --nsig <n> (music/ev, required)
                                --scaling fourier|asd (fourier: |X|·dt [unit·s]; asd: [unit/√Hz])
            spectrogram (spec)  --win <sec> (5.0)  --overlap <%> (50)  --method fft|multitaper (fft)  --nw <NW>
            cwt                 --wavelet cm|mh|pa (cm)  --param <p> (6)  --fmin <Hz> (0.5)  --fmax <Hz> (Nyquist)
            coh (tf)            --ref <index|trace_id> (0)  --method welch|multitaper (welch)  --win <sec> (N/8 samples)
                                --overlap <%> (50)  --nw <NW> (4)  --fmin/--fmax <Hz>  --trim True|False (True)
        Common:
            --no_compress       write uncompressed pickle files

        Examples:
            >> save_tf spectrum 0 --folder_path output/spectra
            >> save_tf sp 0 --folder_path ./spectra --mode music --order 20 --nsig 4
            >> save_tf spec all --folder_path ./spectra --win 10 --overlap 75 --method multitaper
            >> save_tf cwt 0 --folder_path ./spectra --wavelet cm --param 6 --fmin 1 --fmax 20
            >> save_tf coh all --ref 0 --folder_path ./coh --win 20
            """,
            "back2future": """
        Restore the traces to their original state (as loaded), undoing all
        processing applied in this session (filter, rmean, taper, cut, rotate...).

            Example:
                >> filter bandpass 0.1 1.0
                >> back2future
            """
            ,
            "algebra": """
            Apply algebraic expression to the displayed stream traces (tr1, tr2...trN)
            algebra --expression <python_math_expression>

            Arithmetic	+, -, *, /, %	tr1 + tr2 * 2
            Power	**	tr1 ** 2
            Floor Division	//	tr1 // 2
            abs(x)	Absolute value
            sqrt(x)	Square root
            exp(x)	Exponential
            log(x)	Natural logarithm
            log2(x)	Base-2 logarithm
            log10(x)	Base-10 logarithm
            sin, cos, tan, arcsin, arccos, arctan, arctan2
            sinh, cosh, tanh
            ceil(x)	Round up
            floor(x)	Round down
            round(x)	Round to nearest value
            sign(x)	Sign of the signal
            diff(x)	First difference
            cumsum(x)	Cumulative sum
            gradient(x)	Numerical gradient
            real(x)	Real component
            imag(x)	Imaginary component
            pi	π
            e	Euler's number

            Examples:
            - Single group
                algebra --expression tr1 + tr2
                algebra --expression exp(tr1) + sin(tr2) * sqrt(abs(tr3))
                algebra --expression cumsum(tr1)
            - Multiple Groups
                algebra --expression tr1-tr2,10*tr3,tr4**2
            """,
            "filter": """
    filter <type> <fmin> <fmax> [--corners N] [--zerophase Bool] [--ripple R] [--rp R] [--rs R]
        Apply filter to all traces list.

        Supported types:
            - bandpass, highpass, lowpass (Butterworth)
            - cheby1, cheby2, elliptic, bessel

        Parameters:
            fmin/fmax   : Frequency limits in Hz
            --corners   : Filter order (default: 4)
            --zerophase : Forward-backward filtering (default: True)
            --ripple    : Passband ripple (cheby1) or stopband attenuation (cheby2) [dB]
            --rp        : Passband ripple for elliptic filter [dB]
            --rs        : Stopband attenuation for elliptic filter [dB]

        Examples:
            >> filter bandpass 0.1 1.0 --corners 4 --zerophase True
            >> filter cheby1 0.2 2.0 --ripple 1
            >> filter elliptic 0.3 3.0 --rp 0.5 --rs 60
    """,
            "rmean": """
        rmean [--method <simple|linear|constant|demean|polynomial|spline>]
            Remove mean/trend from all traces in the current view.
            Default method: 'simple'.

            Examples:
                >> rmean
                >> rmean --method linear
        """,
            "taper": """
        taper [--type <taper_type>] [--max_percentage <float>]
            Apply a taper to the edges of all traces in the current view.
            Default: type='cosine', max_percentage=0.05.

            Examples:
                >> taper
                >> taper --type hann --max_percentage 0.1
        """,
            "flip": """
        flip [<index>|all]
            Flip the polarity of traces in-place (amplitude inversion).

            The index refers to the traces on the displayed page (as in 'spectrum').
            Without index (or with 'all') every loaded trace is flipped.
            Several traces: a list (0,2) or a range (1-3).

            Examples:
                >> flip
                >> flip 0
                >> flip 0,2
                >> flip 1-3
        """,

            "reverse": """
        reverse [<index>|all]
            Reverse the data points of traces in-place (time reversal).

            The index refers to the traces on the displayed page (as in 'spectrum').
            Without index (or with 'all') every loaded trace is reversed.
            Several traces: a list (0,2) or a range (1-3).

            Examples:
                >> reverse
                >> reverse 0
                >> reverse 0,2
        """,
            "shift": """
    shift --phase <name>
    shift --phase_theo <name>
        Align traces by:
            --phase       → manual picks in stats.picks
            --phase_theo  → theoretical arrivals in stats.geodetic.arrivals

        Example:
            >> shift --phase P
            >> shift --phase_theo S
    """,
            "cut": """
    cut
    cut --phase <name> <before> <after>
    cut --reference <before> <after>
    cut --start <YYYY-MM-DD HH:MM:SS> --end <YYYY-MM-DD HH:MM:SS>
        Trim traces to a time window:
            - Window selected in the plot (keys 'u'/'i' or right-click drag)
            - Phase pick (window around the last pick of that phase)
            - Reference time (key 'w')
            - Absolute UTC interval (date and time, or 2023-01-01T12:00:00)

        Only the real data inside the window is kept (no zero padding).
        Traces without data in the window are removed; use 'b2f' to recover them.

        Examples:
            >> cut
            >> cut --phase P 10 30
            >> cut --reference 5 20
            >> cut --start 2023-01-01 12:00:00 --end 2023-01-01 12:01:00
    """,

            "beam": """

            Run FK beamforming method in sliding windows on current traces.

            beam [--fmin <Hz>] [--fmax <Hz>] [--smax <s/km>] [--grid <step>] [--win <s>] [--overlap <ratio>]

                    Options:
                    --fmin      : Min frequency (Hz)
                    --fmax      : Max frequency (Hz)
                    --smax      : Max slowness (s/km)
                    --grid      : Slowness grid spacing
                    --win       : Window length in seconds
                    --overlap   : Overlap ratio [0-1]

                Later, you can point with the mouse over the plot higher power hills and do:

                press "1" and then "e" for FK slowness map
                press "2" and then "e"  for FK slowness map
                press "3" and then "e" for MTP.COHERENCE slowness map
                press "4" and then "e" for MUSIC slowness map

                Example:
                    >> beam --fmin 1.0 --fmax 3.0 --grid 0.025 --win 3 --overlap 0.05
            """,

            "pm": """
            pm
                Perform particle motion analysis on all valid 3-component trace groups
                (e.g., ZNE, Z12, ZYX). Opens a static plot with polarization projections.

                Output:
                    - Z vs N, Z vs E, N vs E views
                    - Azimuth, Incidence, Rectilinearity, Planarity

                Example:
                    >> pm
            """,
            "xcorr": """  
            xcorr [--ref <index|trace_id>] [--mode <mode>] [--normalize <normalize>] [--trim True|False]
                Cross-correlate all loaded traces against a reference (master) trace.

                Parameters:
                    --ref         Reference trace: index in the trace list or trace id
                                  NET.STA.LOC.CHA (default: 0)
                    --mode        Correlation mode: full, same, valid (default: full)
                    --normalize   Normalization mode: full, naive (default: full)
                    --trim        True: trim to the common start/end times (default: True)

                Examples:
                    >> xcorr --ref 0 --mode full --normalize full --trim False
                    >> xcorr --ref ES.ELOB..HHZ
            """,
            "conv": """
                    conv [--ref <index|trace_id>] [--mode <mode>] [--trim True|False]
                        Convolve all loaded traces with a reference (master) trace.

                        Parameters:
                            --ref         Reference trace: index in the trace list or trace id
                                          NET.STA.LOC.CHA (default: 0)
                            --mode        Mode: full, same, valid (default: full)
                            --trim        True: trim to the common start/end times (default: True)

                        Examples:
                            >> conv --ref 0 --mode full --trim False
                            >> conv --ref ES.ELOB..HHZ
                    """,
            "cwt": """
            cwt <index> <wavelet> <param> [<fmin> <fmax>]
                Perform Continuous Wavelet Transform (CWT) on a trace.

                Parameters:
                    index      : Index of the trace in the current plot
                    wavelet    : Wavelet type. Options:
                                   - cm : Complex Morlet
                                   - mh : Mexican Hat
                                   - pa : Paul
                    param      : Wavelet-specific parameter (e.g., 6 for cm for Fourier match)
                    fmin       : Optional minimum frequency band to display (Hz)
                    fmax       : Optional maximum frequency band to display (Hz)
                    clip       : (Optional) Minimum Power dB (e.g., -100) accepted (default: Minimum Power of the full scalogram)
                    dates      : (Optional) if time axis in Dates UTC

                Example:
                    >> cwt 0 cm 6
                    >> cwt 2 mh 6 0.5 10
                    >> cwt 2 pa 6 0.5 10 -120 --dates

            Picks: the picks and events of the trace are shown and can be edited
            in this window, as in the seismogram window:
                1-6        quick pick at the cursor (P?, PU, PD, S?, SU, SD)
                d          delete the pick under the cursor
                e / double-click   pick asking phase, polarity, event (after 'p';
                           while the prompt is active use 1-6)
            The pick file and the seismogram window are updated.
        """,

            "spectrogram": """
                        spectrogram <index> [<win_sec> <overlap%>] [<clip> (negative value)] 
                        [--method multitaper|fft] [--nw <NW>]
                Plot spectrogram of the selected trace using a moving FFT window, using multitaper.

                Parameters:
                    index        : Index of the trace in the current view
                    win_sec      : (Optional) Window length in seconds (default: 5.0)
                    overlap      : (Optional) Window overlap percentage (default: 50%)
                    clip         : (Optional) Minimum Power dB (e.g., -100) accepted (default: Minimum Power of the full spectrogram)
                    method       : (Optional) Multitaper or fft using a single 5% cosine taper (default Multitaper low bias)
                    nw           : (Optional) Time bandwidth, default (no set) low bias activation
                    dates        : (Optional) Time axis in dates UTC.

                Notes:
                    - Spectrogram shows how power varies with time and frequency.
                    - Use 'spec' or 'spectrogram' — both work the same.

                Examples:
                    >> spectrogram 1
                    >> spec 0 3.0 75
                    >> spec 0 5.0 50 -120
                    >> spectrogram 0 5.0 50 --method fft
                    >> spectrogram 0 5.0 50 --method multitaper --nw 3.5 --dates

            Picks: the picks and events of the trace are shown and can be edited
            in this window, as in the seismogram window:
                1-6        quick pick at the cursor (P?, PU, PD, S?, SU, SD)
                d          delete the pick under the cursor
                e / double-click   pick asking phase, polarity, event (after 'p';
                           while the prompt is active use 1-6)
            The pick file and the seismogram window are updated.
        """,

            "smap": """

            Run slowness map using the FK (or other) beamforming method on all traces.
            smap [--fmin <Hz>] [--fmax <Hz>] [--smax <s/km>] [--grid <step>] [--method FK]

                Options:

                    --method    : Beamforming type ('FK', 'MTP.COHERENCE', 'CAPON' or 'MUSIC), DEFAULT FK
                    --fmin      : Min frequency (Hz)
                    --fmax      : Max frequency (Hz)
                    --smax      : Max slowness (s/km)
                    --grid      : Slowness grid spacing
                    --nsignals  : number of expected signals arriving in the time window (at the same time). For MUSIC algorythm

                Example:
                    >> smap --method CAPON --fmin 1.0 --fmax 3.0 --grid 0.01
                    >> smap --method MUSIC --fmin 1.0 --fmax 3.0 --grid 0.01  --nsignals 1

        """,
            "stack": """
            Stack traces using ObsPy's Stream.stack(). 'mean' (linear) by default.
            'sum' scales the linear stack by N. 'pw:k' phase-weighted, 'root:k' root stack.
            Examples:
                >> stack
                >> stack 0,3,7
                >> stack 0-5 --method root:4
                >> stack all --method pw:2
        """,

            "runpy": """

        runpy <path_to_script.py>
            Run an external Python script against the traces currently
            loaded in the tool.

            The script must define a function with this exact signature:

                def process(stream):
                    # stream is an obspy.Stream built from the current
                    # trace_list. Modify traces in place, add/remove
                    # traces, or just read their headers — then return
                    # the (possibly modified) Stream.
                    return stream

            Useful trace header fields available inside the script:
                tr.stats.geodetic['geodetic']   -> (distance_km, az, backazimuth)
                tr.stats.geodetic['arrivals']   -> list of theoretical phase
                                                    arrivals, e.g. P, S
                tr.stats.geodetic['otime']      -> event origin time
                tr.stats.references             -> list of manually-placed
                                                    reference times (Unix
                                                    timestamps), added by
                                                    pressing 'w' on the plot
                tr.stats.picks                  -> manually added picks
                                                    (phase, time, polarity)

            Whatever the script returns replaces the tool's current
            trace_list, and the view is automatically replotted.

            Note: this executes arbitrary local Python code with no
            sandboxing. Only point it at scripts you trust.

            Examples:
                >> runpy ./scripts/p_window_snr.py
                >> runpy /home/user/analysis/drop_flat_traces.py
        """,

            "rotate": """

        Rotate traces to a specific angle or to the Gear Arc Circle (GAC)
        Usage:
            rotate NE->RT                        # uses back_azimuth from trace header (geodetic), to rotate to the GAC
            rotate NE->RT <back_azimuth>         # uses a single global back_azimuth
            rotate ->LQT <back_azimuth> [inclination]
            rotate ->ZNE                         # orient 1/2, Y/X... to true Z/N/E (needs inventory)
            rotate ZNE->LQT <back_azimuth> [inclination]

        With an inventory loaded (-i), the sensors are first oriented to true Z/N/E using
        the azimuth and dip of each channel: the right way for OBS (Z/1/2) and misoriented
        sensors. Without it, 1/2 and Y/X are only renamed to N/E.
            --no_inventory   skip the orientation, only rename (old behaviour)

        Examples:
            >> rotate NE->RT
            >> rotate NE->RT 45.0
            >> rotate ->LQT 45.0 10.0
            >> rotate ->ZNE
            >> rotate NE->RT --no_inventory


        """,
            "spectrum": """
       spectrum <index>|all [axis_type] [--mode] [--order] [--nsig]
            Plot the amplitude spectrum of one trace or of all displayed traces.

            Parameters:
                index      : Index of the trace in the current plot, or 'all'
                axis_type  : loglog (default), xlog, ylog or linlin
                --mode     : Spectral estimator: fft (default), multitaper,
                             burg, yule, covar, modcovar, minvar (parametric, AR model),
                             music, ev (pseudo-spectra, no physical units)
                --order    : Model order for the parametric modes (default 20).
                             Each spectral peak needs ~2 poles; decimate the trace
                             to study low frequencies instead of raising the order a lot.
                --nsig     : music / ev only (required): signal-subspace dimension,
                             2 per real sinusoid you expect. Must be < --order.

            Examples:
                >> spectrum 0
                >> spectrum all loglog --mode multitaper
                >> sp 2 xlog --mode burg --order 30
                >> sp 0 --mode music --order 20 --nsig 4

        """,
            "deconv": """
                    deconv [--ref <index|trace_id>] [--water <c>] [--gauss <a>] [--tshift <sec>]
                           [--normalize True|False] [--trim True|False] [--taper <fraction>]
                        Deconvolve the displayed traces with respect to a reference trace
                        (water-level spectral division, Clayton & Wiggins 1976).

                        Parameters:
                            --ref        Reference trace: position on this page or trace id (default: 0)
                            --water      Water level, fraction of the max reference power (default: 0.01)
                            --gauss      Gaussian low-pass width a, G(f)=exp(-(2*pi*f)^2/(4*a^2));
                                         a=2.5 is about 1 Hz, as in receiver functions (default: off)
                            --tshift     Seconds of delay so acausal lags are kept; t=0 stays zero lag
                                         (default: 0)
                            --normalize  Scale so the reference deconvolved with itself peaks at 1
                                         (default: True)
                            --trim       Trim all traces to the common time window (default: True)
                            --taper      Cosine taper fraction after demeaning, 0 = off (default: 0.05)

                        Examples:
                            >> deconv
                            >> deconv --ref 0 --water 0.01 --gauss 2.5 --tshift 0
                            >> deconv --ref ES.ELOB..HHZ --water 0.01 --gauss 2.5 --tshift 10

         """,
            "remove_spikes": """
                    remove_spikes [--window <sec>] [--sigma <float>]
                        Remove spikes from all traces with the Hampel filter: samples that depart
                        from the moving median by more than sigma * 1.4826 * MAD are replaced
                        by that median.

                        Parameters:
                            --window   Moving window length in seconds (default: 1.0)
                            --sigma    Detection threshold in robust standard deviations (default: 5)

                        Examples:
                            >> remove_spikes
                            >> remove_spikes --window 2 --sigma 6
                    """,

            "write": """

            write displayed traces to folder in format HDF5, preserving the traces header (picks, refrences, geodetic info ..)

            Usage:
                    write --folder_path <path> [--all]
            """,

            "coh": """
        Coherence / transfer function of the displayed traces with respect to a reference trace.

        Usage:

            coh [--ref <index|trace_id>] [--kind both|transfer|coherence] [--axis loglog|xlog|linlin]
                [--method welch|multitaper] [--win <sec>] [--overlap <pct>] [--nw <n>]
                [--fmin <Hz>] [--fmax <Hz>] [--alpha <a>] [--trim True|False]


        - Use 'coh' or 'tf' — both work the same.
        - To save the results use: save_tf coh

        Example:
            >> coh --ref 0 --kind both --win 20
        """,
            "wiener": """
                wiener [--ncoeff <n>] [--mu off|on|<v>] [--epsilon off|on|<e>]
                       [--update sac|lms] [--start <time> --end <time>]
                    Adaptive Wiener (prediction-error) filter. The filter is designed
                    (Yule-Walker / Levinson) on the design window and applied to the whole trace,
                    which is replaced by the prediction residual (whitened data). Use it as a
                    pre whitener or as a detection preprocessor for transient signals.

                    Design window: the time window selected in the plot (right-click drag, or
                    keys 'u' = start and 'i' = end). It must contain noise only, i.e. not the
                    signal you want to enhance. It can be overridden with --start/--end
                    (ISO format, e.g. 2024-05-01T12:00:00).

                    Parameters:
                        --ncoeff   Filter length including the leading 1; prediction order is
                                   ncoeff-1 (default: 30, maximum 100)
                        --mu       Adaptation step: off = fixed filter, on = 1.95/sum|rho|,
                                   or a number (default: off)
                        --epsilon  Ridge (white-noise) correction relative to rho(0):
                                   off = try 0, 1e-5 ... 1e-2 until stable, on = 0,
                                   or a number (default: off)
                        --update   Adaptive update when mu != 0: sac = as coded in SAC
                                   (default), lms = textbook LMS driven by the error

                    Examples:
                        >> wiener
                        >> wiener --ncoeff 40
                        >> wiener --ncoeff 30 --mu 1e-9 --update lms
                        >> wiener --start 2024-05-01T12:00:00 --end 2024-05-01T12:05:00

        """,
            "rq": """
                        rq [--q <Q>] [--r <km>|header] [--c <km/s>] [--eta <e>] [--fref <Hz>]
                           [--fmax <Hz>] [--max_gain <g>]
                            Remove the seismic Q factor (SAC RQ). The amplitude spectrum of each trace
                            is multiplied by
                                exp( pi * R * f / (Q(f) * C) ),   Q(f) = Q * (f/fref)**eta
                            and the phase is kept (zero-phase correction, no Q dispersion).

                            Parameters:
                                --q         Quality factor (default: 1)
                                --r         Distance in km, or 'header' to read it from the event
                                            geodetic header of each trace (default: 0 = no change)
                                --c         Group velocity in km/s (default: 1)
                                --eta       Frequency exponent of Q, 0 <= eta < 1 (default: 0, as SAC)
                                --fref      Reference frequency of Q when eta != 0 (default: 1 Hz)
                                --fmax      Hold the gain constant above fmax (Hz). Recommended: the gain
                                            grows exponentially and amplifies high-frequency noise
                                --max_gain  Clip the linear gain at this value (e.g. 100)

                            Examples:
                                >> rq --q 200 --r 50 --c 3.5 --fmax 15
                                >> rq --q 100 --r header --c 3.5 --eta 0.5 --max_gain 100
                            """,
            "normalize": """
                normalize [--mode trace|global]
                    Normalize the traces by their maximum absolute amplitude (ObsPy Stream.normalize).

                    Parameters:
                        --mode   trace  : each trace divided by its own max |amplitude| (default),
                                          every trace peaks at 1
                                 global : all traces divided by the max |amplitude| of all traces,
                                          relative amplitudes between traces are kept

                    Notes:
                        - Applies to all loaded traces, not only the displayed page.
                        - Zero or empty traces are skipped.
                        - Use 'global' with sharey: true to compare amplitudes between traces.

                    Examples:
                        >> normalize
                        >> normalize --mode global
                        >> norm --mode global
                        
        """
        }

        # Check if specific command is requested
        if len(args) > 1:
            cmd = args[1].lower()

            # Map command aliases to the key used in detailed_help
            aliases = {
                "sp": "spectrum",
                "spec": "spectrogram",
                "tf": "coh",
                "b2f": "back2future",
                "norm": "normalize",
                "batch": "macro",
                "denoise_dwt": "denoise",
                "differentiate": "diff",
                "integrate": "int",
                "deconvolve": "deconv"
            }
            cmd = aliases.get(cmd, cmd)

            if cmd in detailed_help:
                print(detailed_help[cmd])
            else:
                print(f"[WARN] No detailed help available for '{cmd}'")
            return

        # General summary
        self._print_general_help()


if __name__ == "__main__":
    import multiprocessing as mp

    mp.set_start_method("fork", force=True)  # 'fork' is safest for Matplotlib on macOS



