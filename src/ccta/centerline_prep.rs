//! Loading a centerline file and bringing a centerline into the form the CCTA steps expect:
//! branches known, oriented from the ostium, evenly spaced and smooth.

use std::path::Path;

use crate::intravascular::io::input::{
    read_centerline_csv, read_centerline_vtp, CenterlineFileError,
};
use crate::report::Report;
use crate::types::native::Centerline;

/// What [`prepare_centerline`] does to a centerline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrepareSettings {
    /// Arc length between the points after resampling, in mm. `None` or 0 keeps the points.
    pub spacing_mm: Option<f64>,
    /// Passed to [`Centerline::calculate_branches`] when the branches have to be found.
    pub branch_spacing_tolerance: f64,
    /// Arc length cut off the start of branch 0, in mm (e.g. the aortic inlet).
    pub rm_start_mm: f64,
    /// Half-width of the Gaussian smoothing kernel in points. 0 leaves the centerline as it is.
    pub smooth_sigma: f64,
}

impl Default for PrepareSettings {
    fn default() -> Self {
        Self {
            spacing_mm: None,
            branch_spacing_tolerance: 2.0,
            rm_start_mm: 0.0,
            smooth_sigma: 2.5,
        }
    }
}

/// Reads a centerline file: a `.vtp` file with its branches, any other file as text with one
/// `x,y,z` point per line (see [`read_centerline_csv`]).
///
/// `name` says which centerline it is in the messages ("Aorta", "RCA", "LCA"). A file that
/// cannot be read is reported before the error is returned.
pub fn load_centerline(
    path: &Path,
    name: &str,
    report: &mut dyn Report,
) -> Result<Centerline, CenterlineFileError> {
    let is_vtp = path.to_string_lossy().to_lowercase().ends_with(".vtp");
    let loaded = if is_vtp {
        read_centerline_vtp(path).map_err(|e| CenterlineFileError::Vtp(format!("{e:#}")))
    } else {
        read_centerline_csv(path)
    };
    match &loaded {
        Ok(centerline) => report.info(&format!(
            "Loaded {name} centerline{}: {} points",
            if is_vtp { " from VTP" } else { "" },
            centerline.points.len()
        )),
        Err(error) => report.info(&format!(
            "Error reading {name} centerline from {}: {error}",
            path.display()
        )),
    }
    loaded
}

/// The standard preparation of a centerline, in this order:
///
/// 1. find the branches, for a coronary (`reference` given) that has none yet. A centerline
///    from a `.vtp` file brings its branches, and the aorta has none to find;
/// 2. cut the stretch every side branch of some export formats runs along the main branch;
/// 3. cut `rm_start_mm` off the start of branch 0;
/// 4. resample to `spacing_mm`;
/// 5. orient towards `reference` (the aorta, for a coronary), or by the highest z without one;
/// 6. smooth.
pub fn prepare_centerline(
    centerline: &Centerline,
    reference: Option<&Centerline>,
    settings: &PrepareSettings,
) -> Centerline {
    let mut prepared = centerline.clone();
    if reference.is_some() && prepared.branch_start_indices.len() <= 1 {
        prepared.calculate_branches(settings.branch_spacing_tolerance);
    }
    prepared.remove_branch_overlap();
    if settings.rm_start_mm > 0.0 {
        prepared.trim_start(settings.rm_start_mm);
    }
    if let Some(spacing) = settings.spacing_mm.filter(|&spacing| spacing != 0.0) {
        prepared.resample(spacing);
    }
    match reference {
        Some(reference) => prepared.orient_to_reference(reference),
        None => prepared.orient_by_max_z(),
    }
    if settings.smooth_sigma > 0.0 {
        prepared.smooth(settings.smooth_sigma);
    }
    prepared
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Collected;

    const DATA: &str = "examples/data";

    fn load(file: &str) -> Centerline {
        load_centerline(
            Path::new(&format!("{DATA}/{file}")),
            "Test",
            &mut Collected::default(),
        )
        .unwrap()
    }

    #[test]
    fn test_load_centerline_picks_the_reader_by_extension_and_says_what_it_read() {
        let mut report = Collected::default();
        let vtp = load_centerline(Path::new(&format!("{DATA}/rca_cl.vtp")), "RCA", &mut report);
        let csv = load_centerline(
            Path::new(&format!("{DATA}/centerline_raw.csv")),
            "Aorta",
            &mut report,
        );
        assert!(vtp.unwrap().branch_start_indices.len() > 1);
        assert_eq!(csv.unwrap().branch_start_indices, vec![0]);
        assert_eq!(
            report.infos,
            vec![
                "Loaded RCA centerline from VTP: 2652 points",
                "Loaded Aorta centerline: 188 points",
            ]
        );
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn test_load_centerline_reports_the_file_it_could_not_read() {
        let mut report = Collected::default();
        let csv = load_centerline(Path::new("no/such.csv"), "LCA", &mut report);
        assert_eq!(
            csv.unwrap_err(),
            CenterlineFileError::NotFound("no/such.csv".to_string())
        );
        let vtp = load_centerline(Path::new("no/such.VTP"), "LCA", &mut report);
        let CenterlineFileError::Vtp(message) = vtp.unwrap_err() else {
            panic!("a .VTP path is read as VTP");
        };
        assert!(
            message.starts_with("cannot open \"no/such.VTP\""),
            "{message}"
        );
        assert_eq!(
            report.infos,
            vec![
                "Error reading LCA centerline from no/such.csv: no/such.csv not found.".to_string(),
                format!("Error reading LCA centerline from no/such.VTP: {message}"),
            ]
        );
    }

    #[test]
    fn test_prepare_is_the_chain_of_its_steps() {
        let aorta = prepare_centerline(
            &load("ao_cl.vtp"),
            None,
            &PrepareSettings {
                spacing_mm: Some(1.0),
                ..Default::default()
            },
        );
        let mut by_hand = load("ao_cl.vtp");
        by_hand.remove_branch_overlap();
        by_hand.resample(1.0);
        by_hand.orient_by_max_z();
        by_hand.smooth(2.5);
        assert_eq!(aorta, by_hand);

        let settings = PrepareSettings {
            spacing_mm: Some(1.0),
            rm_start_mm: 5.0,
            smooth_sigma: 0.0,
            ..Default::default()
        };
        let rca = prepare_centerline(&load("rca_cl.vtp"), Some(&aorta), &settings);
        let mut by_hand = load("rca_cl.vtp");
        by_hand.remove_branch_overlap();
        by_hand.trim_start(5.0);
        by_hand.resample(1.0);
        by_hand.orient_to_reference(&aorta);
        assert_eq!(rca, by_hand);
    }

    #[test]
    fn test_prepare_finds_branches_only_for_a_coronary_without_them() {
        let aorta = prepare_centerline(&load("ao_cl.vtp"), None, &PrepareSettings::default());
        let flat = load("centerline_rca.csv");
        assert_eq!(flat.branch_start_indices.len(), 1);
        let settings = PrepareSettings {
            smooth_sigma: 0.0,
            ..Default::default()
        };

        let mut by_hand = flat.clone();
        by_hand.calculate_branches(settings.branch_spacing_tolerance);
        by_hand.remove_branch_overlap();
        by_hand.orient_to_reference(&aorta);
        assert_eq!(prepare_centerline(&flat, Some(&aorta), &settings), by_hand);

        // Without a reference it is treated as an aorta: no branch detection.
        let mut by_hand = flat.clone();
        by_hand.remove_branch_overlap();
        by_hand.orient_by_max_z();
        assert_eq!(prepare_centerline(&flat, None, &settings), by_hand);

        // Zero spacing keeps the points, like no spacing.
        let zero = PrepareSettings {
            spacing_mm: Some(0.0),
            ..settings
        };
        assert_eq!(
            prepare_centerline(&flat, None, &zero),
            prepare_centerline(&flat, None, &settings)
        );
    }
}
