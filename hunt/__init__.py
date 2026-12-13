"""asteroid-hunt: KBMOD-based moving-object search on ZTF difference images.

Modules
  ztf      IRSA queries, planning, parallel cached downloads
  stack    load / calibrate / align a quadrant time series, masks, parallax shifts, binning
  search   distance & velocity grids, coarse KBMOD GPU search, full-resolution refinement
  inject   synthetic moving objects for recovery tests
  vet      merging, quality metrics, known-object matching (SkyBoT), report
  cli      command line:  python -m hunt {plan,run,batch} ...
"""
