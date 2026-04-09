from kf_target_tracker import KfTargetTracker

class KfInfoMap:
    def __init__(self, ids, trackers, given_dict=None):
        # Assuming 'ids' is a list of IDs and 'trackers' is a list of Particletracker instances
        if given_dict != None:
            self.id_tracker = given_dict
        else:
            self.id_tracker = {id_: tracker for id_, tracker in zip(ids, trackers)}

    def propagate_all(self, total_time, except_id = None):
        for id_, tracker in self.id_tracker.items():
            if id_ == except_id:
                continue
            tracker.propagate(total_time)

    def get_overall_std(self):
        std_out = 0
        for tracker in self.id_tracker.values():
            std_out += tracker.get_pos_std()
        # print(f"std out is {std_out}")
        return std_out