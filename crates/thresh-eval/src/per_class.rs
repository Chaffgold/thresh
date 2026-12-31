//! Per-class MOT evaluation (automotive-tracking-pipeline, task 4.1).
//!
//! Follows the nuScenes convention: evaluation is performed **per class** by
//! filtering ground truth and tracks down to one class and running the
//! standard metrics on each filtered stream (filter-then-evaluate), rather
//! than mixing classes inside one association problem. The aggregate report
//! also carries the class-averaged MOTA (the mean over per-class MOTAs, akin
//! to how nuScenes averages its tracking metrics over classes). AMOTA and AMOTP
//! exist per class only; their aggregates are class means, as in nuScenes.

use std::collections::{BTreeMap, HashMap};

use thresh_core::track::TargetClass;

use crate::amota::{AmotaError, AmotaParams, compute_amota};
use crate::hota::compute_hota_at_threshold;
use crate::matching::FrameData;
use crate::metrics::{compute_idf1, compute_mot_metrics};
use crate::report::{ClassReport, EvalReport};

/// One evaluation frame with class-tagged ground truth and tracks.
///
/// Identities must be unique within a frame across all classes. The per-class
/// metrics separate the classes, but the class-blind overall metrics do not.
#[derive(Debug, Clone, Default)]
pub struct ClassedFrameData {
    /// Ground truth `[(id, [x,y,z], class)]`.
    pub gt: Vec<(u64, [f64; 3], TargetClass)>,
    /// Tracker output `[(id, [x,y,z], class)]`.
    pub tracks: Vec<(u64, [f64; 3], TargetClass)>,
}

impl ClassedFrameData {
    /// Drop the class tags (the aggregate, class-blind view).
    pub fn untagged(&self) -> FrameData {
        FrameData {
            gt: self.gt.iter().map(|&(id, p, _)| (id, p)).collect(),
            tracks: self.tracks.iter().map(|&(id, p, _)| (id, p)).collect(),
        }
    }
}

/// Split classed frames into one class-blind `FrameData` stream per class
/// (every class that appears in either ground truth or tracks gets a stream;
/// frames are kept aligned so temporal metrics like ID switches still work).
pub fn split_frames_by_class(frames: &[ClassedFrameData]) -> BTreeMap<String, Vec<FrameData>> {
    let mut classes: Vec<TargetClass> = frames
        .iter()
        .flat_map(|f| {
            f.gt.iter()
                .map(|&(_, _, c)| c)
                .chain(f.tracks.iter().map(|&(_, _, c)| c))
        })
        .collect();
    classes.sort_by_key(|c| format!("{c:?}"));
    classes.dedup();

    classes
        .into_iter()
        .map(|class| {
            let stream: Vec<FrameData> = frames
                .iter()
                .map(|f| FrameData {
                    gt: f
                        .gt
                        .iter()
                        .filter(|&&(_, _, c)| c == class)
                        .map(|&(id, p, _)| (id, p))
                        .collect(),
                    tracks: f
                        .tracks
                        .iter()
                        .filter(|&&(_, _, c)| c == class)
                        .map(|&(id, p, _)| (id, p))
                        .collect(),
                })
                .collect();
            (format!("{class:?}"), stream)
        })
        .collect()
}

/// Compute per-class MOT metrics (filter-then-evaluate per class). AMOTA and
/// AMOTP stay absent; see [`build_classed_report_with_scores`].
pub fn compute_per_class_mot(
    frames: &[ClassedFrameData],
    distance_threshold: f64,
) -> Vec<ClassReport> {
    split_frames_by_class(frames)
        .into_iter()
        .map(|(class_name, stream)| {
            let (mota, _motp, _idsw) = compute_mot_metrics(&stream, distance_threshold);
            let (hota, _deta, _assa) = compute_hota_at_threshold(&stream, distance_threshold);
            let count = stream.iter().map(|f| f.gt.len()).sum();
            ClassReport {
                class_name,
                mota,
                hota,
                count,
                idf1: Some(compute_idf1(&stream, distance_threshold)),
                amota: None,
                amotp: None,
            }
        })
        .collect()
}

/// Mean of the per-class MOTAs over classes that have ground truth (the
/// class-averaged aggregate used alongside the class-blind overall MOTA).
pub fn class_averaged_mota(per_class: &[ClassReport]) -> f64 {
    let with_gt: Vec<&ClassReport> = per_class.iter().filter(|c| c.count > 0).collect();
    if with_gt.is_empty() {
        return 0.0;
    }
    with_gt.iter().map(|c| c.mota).sum::<f64>() / with_gt.len() as f64
}

/// Build a full [`EvalReport`] from classed frames: class-blind overall
/// metrics plus the per-class breakdown, without AMOTA and AMOTP.
pub fn build_classed_report(frames: &[ClassedFrameData], distance_threshold: f64) -> EvalReport {
    let untagged: Vec<FrameData> = frames.iter().map(ClassedFrameData::untagged).collect();
    let (mota, motp, id_switches) = compute_mot_metrics(&untagged, distance_threshold);
    let idf1 = compute_idf1(&untagged, distance_threshold);
    let (hota, _deta, _assa) = compute_hota_at_threshold(&untagged, distance_threshold);
    let per_class = compute_per_class_mot(frames, distance_threshold);
    EvalReport {
        mota,
        motp,
        idf1,
        hota,
        id_switches,
        total_gt: untagged.iter().map(|f| f.gt.len()).sum(),
        total_tracks: untagged.iter().map(|f| f.tracks.len()).sum(),
        per_class,
        amota: None,
        amotp: None,
        gospa: None,
        consistency: None,
    }
}

/// [`build_classed_report`] plus AMOTA and AMOTP per class and as means over
/// the classes with ground truth.
///
/// `track_scores` holds one confidence score per track. `amota` sets its own
/// distance threshold, which is not `distance_threshold`.
///
/// # Errors
///
/// As [`compute_amota`]: a track without a finite score, or an invalid
/// parameter.
pub fn build_classed_report_with_scores(
    frames: &[ClassedFrameData],
    distance_threshold: f64,
    track_scores: &HashMap<u64, f64>,
    amota: &AmotaParams,
) -> Result<EvalReport, AmotaError> {
    let mut report = build_classed_report(frames, distance_threshold);
    // Both iterate over the classes in the order of their names.
    let streams = split_frames_by_class(frames).into_values();
    for (class, stream) in report.per_class.iter_mut().zip(streams) {
        if let Some(result) = compute_amota(&stream, track_scores, amota)? {
            class.amota = Some(result.amota);
            class.amotp = Some(result.amotp);
        }
    }
    report.amota = mean(report.per_class.iter().filter_map(|c| c.amota));
    report.amotp = mean(report.per_class.iter().filter_map(|c| c.amotp));
    Ok(report)
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, count) = values.fold((0.0, 0usize), |(sum, count), x| (sum + x, count + 1));
    (count > 0).then_some(sum / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two cars tracked perfectly; one pedestrian missed entirely.
    fn mixed_frames() -> Vec<ClassedFrameData> {
        (0..10)
            .map(|t| {
                let t = t as f64;
                ClassedFrameData {
                    gt: vec![
                        (1, [t * 10.0, 0.0, 0.0], TargetClass::Car),
                        (2, [t * 10.0, 20.0, 0.0], TargetClass::Car),
                        (3, [5.0, t * 1.0, 0.0], TargetClass::Pedestrian),
                    ],
                    tracks: vec![
                        (101, [t * 10.0, 0.0, 0.0], TargetClass::Car),
                        (102, [t * 10.0, 20.0, 0.0], TargetClass::Car),
                    ],
                }
            })
            .collect()
    }

    #[test]
    fn per_class_separates_perfect_cars_from_missed_pedestrian() {
        let reports = compute_per_class_mot(&mixed_frames(), 1.0);
        assert_eq!(reports.len(), 2);
        let car = reports.iter().find(|c| c.class_name == "Car").unwrap();
        let ped = reports
            .iter()
            .find(|c| c.class_name == "Pedestrian")
            .unwrap();
        assert!((car.mota - 1.0).abs() < 1e-10, "cars perfect: {}", car.mota);
        assert_eq!(car.count, 20);
        assert!(
            (ped.mota - 0.0).abs() < 1e-10,
            "pedestrian missed: {}",
            ped.mota
        );
        assert_eq!(ped.count, 10);
    }

    #[test]
    fn class_blind_overall_differs_from_class_average() {
        let frames = mixed_frames();
        let report = build_classed_report(&frames, 1.0);
        // Overall (class-blind): 10 FN out of 30 GT → MOTA = 2/3.
        assert!((report.mota - 2.0 / 3.0).abs() < 1e-10, "{}", report.mota);
        // Class-averaged: (1.0 + 0.0) / 2 = 0.5.
        let avg = class_averaged_mota(&report.per_class);
        assert!((avg - 0.5).abs() < 1e-10, "{avg}");
        assert_eq!(report.total_gt, 30);
        assert_eq!(report.total_tracks, 20);
    }

    /// Spec "Per-class metric breakdown" and "Metrics are broken down by class".
    #[test]
    fn report_with_scores_has_every_metric_per_class_and_overall() {
        let mut frames = mixed_frames();
        // The first car changes its track at half time, and a bus is reported
        // that does not exist.
        for frame in &mut frames[5..] {
            frame.tracks[0].0 = 103;
        }
        for frame in &mut frames {
            frame
                .tracks
                .push((201, [500.0, 0.0, 0.0], TargetClass::Bus));
        }
        let scores = HashMap::from([(101, 0.9), (102, 0.8), (103, 0.7), (201, 0.1)]);
        let params = AmotaParams::nuscenes();
        let report = build_classed_report_with_scores(&frames, 1.0, &scores, &params).unwrap();
        let class = |name: &str| {
            let mut classes = report.per_class.iter();
            classes.find(|c| c.class_name == name).unwrap()
        };

        let car = class("Car");
        // 15 of 20 frames keep their identity.
        assert_eq!(car.idf1, Some(0.75));
        assert!(car.mota > 0.9 && car.hota > 0.0);
        // No false track, and 19 of 20 matches are not an ID switch: the
        // points up to a recall of 0.95 are reached.
        assert_eq!(car.amota, Some(37.0 / 40.0));
        let pedestrian = class("Pedestrian");
        assert_eq!((pedestrian.idf1, pedestrian.amota), (Some(0.0), Some(0.0)));
        assert_eq!(pedestrian.amotp, Some(2.0));
        // Spec "No ground truth": absent, and not part of the means.
        assert_eq!((class("Bus").amota, class("Bus").amotp), (None, None));
        assert_eq!(report.amota, Some(37.0 / 80.0));
        assert_eq!(
            report.amotp,
            Some((car.amotp.unwrap() + pedestrian.amotp.unwrap()) / 2.0)
        );

        // The aggregate ignores the class tags.
        let untagged: Vec<FrameData> = frames.iter().map(ClassedFrameData::untagged).collect();
        let (mota, motp, _) = compute_mot_metrics(&untagged, 1.0);
        assert_eq!((report.mota, report.motp), (mota, motp));
        assert_eq!(report.idf1, compute_idf1(&untagged, 1.0));
        assert_eq!(report.hota, compute_hota_at_threshold(&untagged, 1.0).0);

        // The table shows the same values in the right columns.
        let table = report.to_table();
        let cells = |name: &str| -> Vec<String> {
            let row = table.lines().find(|l| l.starts_with(name)).unwrap();
            row.split_whitespace().skip(1).map(str::to_string).collect()
        };
        let show = |x: f64| format!("{x:.4}");
        assert_eq!(
            cells("Overall")[5..],
            [show(report.amota.unwrap()), show(report.amotp.unwrap())]
        );
        assert_ne!(cells("Overall")[5], cells("Overall")[6]);
        assert_eq!(
            cells("Car"),
            [
                show(car.mota),
                "0.7500".into(),
                show(car.hota),
                show(car.amota.unwrap()),
                show(car.amotp.unwrap()),
                "20".into()
            ]
        );

        // Spec "JSON output format".
        let json: serde_json::Value = serde_json::from_str(&report.to_json()).unwrap();
        assert_eq!(json["amota"], 37.0 / 80.0);
        assert_eq!(json["per_class"][1]["class_name"], "Car");
        assert_eq!(json["per_class"][1]["idf1"], 0.75);
        assert!(json["per_class"][0].get("amota").is_none());
    }

    /// Spec "No track scores".
    #[test]
    fn report_without_scores_has_no_amota() {
        let report = build_classed_report(&mixed_frames(), 1.0);
        assert_eq!((report.amota, report.amotp), (None, None));
        for class in &report.per_class {
            assert!(class.idf1.is_some());
            assert_eq!((class.amota, class.amotp), (None, None));
        }
        assert!(!report.to_json().contains("amot"));
        let table = report.to_table();
        let overall = table.lines().find(|l| l.starts_with("Overall")).unwrap();
        assert!(overall.trim_end().ends_with("-          -"), "{overall}");
    }

    #[test]
    fn report_with_a_missing_score_is_an_error() {
        let result = build_classed_report_with_scores(
            &mixed_frames(),
            1.0,
            &HashMap::from([(101, 0.9)]),
            &AmotaParams::nuscenes(),
        );
        assert_eq!(
            result.unwrap_err(),
            AmotaError::MissingScore { track_id: 102 }
        );
    }

    #[test]
    fn cross_class_id_collisions_do_not_leak_between_streams() {
        // The same numeric id used by a Car GT and a Pedestrian GT must stay
        // in separate per-class streams (no spurious matches or switches).
        let frames: Vec<ClassedFrameData> = (0..5)
            .map(|t| {
                let t = t as f64;
                ClassedFrameData {
                    gt: vec![
                        (7, [t * 10.0, 0.0, 0.0], TargetClass::Car),
                        (7, [0.0, t * 1.0, 0.0], TargetClass::Pedestrian),
                    ],
                    tracks: vec![
                        (7, [t * 10.0, 0.0, 0.0], TargetClass::Car),
                        (7, [0.0, t * 1.0, 0.0], TargetClass::Pedestrian),
                    ],
                }
            })
            .collect();
        for report in compute_per_class_mot(&frames, 1.0) {
            assert!(
                (report.mota - 1.0).abs() < 1e-10,
                "{}: {}",
                report.class_name,
                report.mota
            );
        }
    }

    #[test]
    fn class_average_ignores_track_only_classes() {
        // A class that appears only in tracker output (all false positives)
        // has no GT; it must not dilute the class-averaged MOTA.
        let frames = vec![ClassedFrameData {
            gt: vec![(1, [0.0, 0.0, 0.0], TargetClass::Car)],
            tracks: vec![
                (101, [0.0, 0.0, 0.0], TargetClass::Car),
                (201, [50.0, 0.0, 0.0], TargetClass::Bus),
            ],
        }];
        let reports = compute_per_class_mot(&frames, 1.0);
        assert_eq!(reports.len(), 2, "Bus stream still reported");
        let avg = class_averaged_mota(&reports);
        assert!(
            (avg - 1.0).abs() < 1e-10,
            "only Car (with GT) counts: {avg}"
        );
    }
}
